import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request, Response

from app.api.routes import api_router, service_router
from app.config import get_settings
from app.db import create_engine
from app.logging_config import setup_logging
from app.storage import Storage
from app.tasks import Publisher
from app.version import get_app_version

logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    app.state.engine = create_engine(settings.database_url)
    try:
        async with AsyncExitStack() as stack:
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
        await app.state.engine.dispose()
        logger.info("app stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(title=settings.app_name, version=get_app_version(), lifespan=lifespan)
    app.include_router(service_router)
    app.include_router(api_router)

    @app.middleware("http")
    async def access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request handled",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        return response

    return app


app = create_app()
