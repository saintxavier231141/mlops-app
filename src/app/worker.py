import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from contextvars import copy_context
from uuid import NAMESPACE_URL, UUID, uuid5

import uvicorn
from fastapi import FastAPI
from faststream import AckPolicy
from faststream.rabbit import RabbitMessage
from opentelemetry import trace
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.db import create_engine
from app.forecast import load_forecast
from app.logging_config import bind_task, setup_logging
from app.scenarios import Scenario, Scenarios
from app.storage import Storage
from app.tasks import Task, broker_for, declare, queues
from app.telemetry import failure, monitor, propagator, tel

logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, settings, storage, forecast, pool):
        self.settings = settings
        self.storage = storage
        self.forecast = forecast
        self.pool = pool
        self.slots = asyncio.Semaphore(settings.concurrency)
        self.active = 0

    async def process(self, message):
        headers = message.headers if isinstance(message.headers, dict) else {}
        try:
            task = Task.model_validate_json(message.body)
        except ValueError:
            task = None
        key = task.id if task else uuid5(NAMESPACE_URL, message.body.hex())
        if not task and headers.get("task_id"):
            with suppress(ValueError):
                key = UUID(str(headers["task_id"]))
        context = propagator.extract(headers)
        if not headers.get("traceparent") and not task:
            context = propagator.extract({"traceparent": f"00-{key.hex}-{key.hex[:16]}-01"})
        attrs = {"task_id": str(key), "messaging.destination.name": queues(self.settings)[0].name}
        redelivered = getattr(message.raw_message, "redelivered", False) is True
        async with self.slots:
            with (
                bind_task(key),
                tel.tracer.start_as_current_span(
                    "process", context=context, kind=trace.SpanKind.CONSUMER, attributes=attrs
                ) as span,
            ):
                self.active += 1
                tel.active.add(1)
                try:
                    attempt = 1
                    if redelivered:
                        tel.retries.add(1)
                        row = await self.storage.read(key)
                        if row:
                            attempt = row["failures"] + 1
                    elif str(headers.get("published_ns", "")).isdigit():
                        elapsed = max(0, (time.time_ns() - int(headers["published_ns"])) / 1e6)
                        span.set_attribute("queue.wait_ms", elapsed)
                    span.set_attribute("attempt", attempt)
                    logger.info(
                        "processing", extra={"attempt": attempt, "redelivered": redelivered}
                    )
                    await self.handle(message, key, task, span)
                except (SQLAlchemyError, OSError, TimeoutError) as exc:
                    error = RuntimeError(type(exc).__name__)
                    failure(error)
                    logger.error(
                        "storage unavailable", exc_info=(type(error), error, exc.__traceback__)
                    )
                    await asyncio.sleep(1)
                    await message.reject(requeue=True)
                finally:
                    self.active -= 1
                    tel.active.add(-1)

    async def predict(self, task):
        started = time.perf_counter()
        params = {
            "model.alias": self.settings.model_alias,
            "model.version": str(self.forecast.version),
        }
        with tel.tracer.start_as_current_span(
            "inference", attributes=params, record_exception=False
        ) as span:
            try:
                await asyncio.sleep(self.settings.inference_ms / 1000)
                return await asyncio.get_running_loop().run_in_executor(
                    self.pool, copy_context().run, self.forecast.predict, task.inputs
                )
            except Exception as exc:
                span.record_exception(RuntimeError(type(exc).__name__))
                raise
            finally:
                tel.inference.record(time.perf_counter() - started)

    async def handle(self, message, key, task, span):
        try:
            if not task:
                raise ValueError("Invalid task envelope")
            result = await self.predict(task)
        except Exception as exc:
            error = RuntimeError(type(exc).__name__)
            failure(error)
            count = await self.storage.failed(
                key, task.created if task else time.time(), self.settings.attempts
            )
            if count is None:
                await message.ack()
                return
            span.set_attribute("attempt", count)
            tel.processed.add(1, {"outcome": "error"})
            logger.error(
                "processing failed",
                extra={"attempt": count, "error": type(exc).__name__},
                exc_info=(type(error), error, exc.__traceback__),
            )
            if count >= self.settings.attempts:
                await message.reject(requeue=False)
                tel.processed.add(1, {"outcome": "dlq"})
                span.add_event("dead_letter", {"attempt": count})
                logger.error("sent to DLQ", extra={"attempt": count})
            else:
                await asyncio.sleep(min(0.1 * 2 ** (count - 1), 2))
                await message.reject(requeue=True)
            return
        with tel.tracer.start_as_current_span(
            "db.write", attributes={"db.system.name": "postgresql"}
        ):
            await self.storage.complete(task, result)
        await message.ack()
        tel.processed.add(1, {"outcome": "ok"})
        tel.duration.record(max(0, time.time() - task.created))
        logger.info("result saved", extra={"version": str(self.forecast.version)})


def subscribe(broker, settings, worker):
    queue, _ = queues(settings)

    @broker.subscriber(queue, ack_policy=AckPolicy.MANUAL, no_reply=True)
    async def consume(message: RabbitMessage):
        await worker.process(message)

    return consume


@asynccontextmanager
async def lifespan(app):
    settings = get_settings()
    async with monitor(settings, "worker"), running(app, settings):
        yield


@asynccontextmanager
async def running(app, settings):
    if not settings.tracking_uri:
        raise ValueError("APP_TRACKING_URI")
    forecast = await asyncio.to_thread(load_forecast, settings)
    setup_logging(settings.log_level, "worker")
    logger.info("model loaded", extra={"alias": settings.model_alias, "version": forecast.version})
    engine = create_engine(settings.database_url)
    storage = Storage(engine)
    broker = broker_for(settings)
    try:
        await storage.init()
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            worker = Worker(settings, storage, forecast, pool)
            app.state.worker = worker
            app.state.scenarios = Scenarios(settings, forecast)
            subscribe(broker, settings, worker)
            try:
                await broker.connect()
                await declare(broker, settings)
                await broker.start()
                yield
            finally:
                logger.info("shutdown started", extra={"active": worker.active})
                await broker.stop()
                logger.info("shutdown complete", extra={"active": worker.active})
    finally:
        await engine.dispose()


app = FastAPI(lifespan=lifespan)


@app.post("/scenario")
async def scenario(item: Scenario):
    async with app.state.worker.slots:
        return await app.state.scenarios.calculate(item)


@app.get("/healthz")
async def health():
    worker = app.state.worker
    return {"status": "ok", "active": worker.active, "version": worker.forecast.version}


if __name__ == "__main__":
    setup_logging(get_settings().log_level, "worker")
    uvicorn.run(
        app,
        host=get_settings().worker_host,
        log_config=None,
        port=get_settings().worker_port,
        access_log=False,
    )
