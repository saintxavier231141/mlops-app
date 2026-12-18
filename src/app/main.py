import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request, Response
from opentelemetry import trace

from app.api.chat import router as chat_router
from app.api.routes import api_router, service_router
from app.config import get_settings
from app.db import create_engine
from app.logging_config import bind_task, setup_logging
from app.storage import Storage
from app.tasks import Publisher
from app.telemetry import failure, monitor, propagator, tel
from app.version import get_app_version

logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    app.state.engine = create_engine(settings.database_url)
    try:
        async with monitor(settings, "api"), AsyncExitStack() as stack:
            app.state.publisher = None
            app.state.storage = Storage(app.state.engine)
            if settings.rabbit_url:
                await app.state.storage.init()
                app.state.publisher = await stack.enter_async_context(Publisher(settings))
            logger.info(
                "app started", extra={"version": get_app_version(), "git_sha": settings.git_sha}
            )
            yield
    finally:
        logger.info("shutdown started")
        await app.state.engine.dispose()
        logger.info("shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(title=settings.app_name, version=get_app_version(), lifespan=lifespan)
    app.include_router(service_router)
    app.include_router(api_router)
    app.include_router(chat_router)

    @app.middleware("http")
    async def access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        path = request.url.path
        if path in {"/healthz", "/api/v1/health"}:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        key = None
        if path == "/api/v1/tasks" and request.method == "POST":
            key = uuid.uuid4()
            request.state.task_id = key
        elif path.startswith("/api/v1/tasks/"):
            try:
                key = uuid.UUID(path.rsplit("/", 1)[1])
            except ValueError:
                key = None
        started = time.perf_counter()
        with (
            bind_task(key),
            tel.tracer.start_as_current_span(
                request.method,
                context=propagator.extract(request.headers),
                kind=trace.SpanKind.SERVER,
            ) as span,
        ):
            if key:
                span.set_attribute("task_id", str(key))
            response = await call_next(request)
            route = getattr(request.scope.get("route"), "path", "unknown")
            code = response.status_code
            duration = time.perf_counter() - started
            span.update_name(f"{request.method} {route}")
            span.set_attributes({"http.route": route, "http.response.status_code": code})
            attrs = {"route": route, "status": str(code)}
            tel.requests.add(1, attrs)
            tel.response.record(duration, attrs)
            if code >= 500:
                failure(RuntimeError(f"HTTP {code}"))
            response.headers["X-Request-ID"] = request_id
            ctx = span.get_span_context()
            if ctx.is_valid:
                response.headers["X-Trace-ID"] = trace.format_trace_id(ctx.trace_id)
            logger.log(
                logging.WARNING if code >= 400 else logging.INFO,
                "request handled",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "route": route,
                    "status": code,
                    "duration_ms": round(duration * 1000, 2),
                },
            )
            return response

    return app


app = create_app()
