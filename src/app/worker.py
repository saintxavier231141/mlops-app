import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from uuid import NAMESPACE_URL, uuid5

import uvicorn
from fastapi import FastAPI
from faststream import AckPolicy
from faststream.rabbit import RabbitMessage
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.db import create_engine
from app.forecast import load_forecast
from app.storage import Storage
from app.tasks import Task, broker_for, declare, queues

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
        async with self.slots:
            self.active += 1
            try:
                await self.handle(message)
            except (SQLAlchemyError, OSError, TimeoutError):
                logger.exception("Database unavailable")
                await asyncio.sleep(1)
                await message.reject(requeue=True)
            finally:
                self.active -= 1

    async def handle(self, message):
        task = None
        try:
            task = Task.model_validate_json(message.body)
            await asyncio.sleep(self.settings.inference_ms / 1000)
            result = await asyncio.get_running_loop().run_in_executor(
                self.pool, self.forecast.predict, task.inputs
            )
        except Exception as exc:
            key = task.id if task else uuid5(NAMESPACE_URL, message.body.hex())
            count = await self.storage.failed(
                key, task.created if task else time.time(), self.settings.attempts
            )
            if count is None:
                await message.ack()
                return
            logger.warning("Task %s attempt %s: %s", key, count, type(exc).__name__)
            if count >= self.settings.attempts:
                await message.reject(requeue=False)
            else:
                await asyncio.sleep(min(0.1 * 2 ** (count - 1), 2))
                await message.reject(requeue=True)
            return
        await self.storage.complete(task, result)
        await message.ack()


def subscribe(broker, settings, worker):
    queue, _ = queues(settings)

    @broker.subscriber(queue, ack_policy=AckPolicy.MANUAL, no_reply=True)
    async def consume(message: RabbitMessage):
        await worker.process(message)

    return consume


@asynccontextmanager
async def lifespan(app):
    settings = get_settings()
    if not settings.tracking_uri:
        raise ValueError("APP_TRACKING_URI")
    forecast = await asyncio.to_thread(load_forecast, settings)
    engine = create_engine(settings.database_url)
    storage = Storage(engine)
    broker = broker_for(settings)
    try:
        await storage.init()
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            worker = Worker(settings, storage, forecast, pool)
            app.state.worker = worker
            subscribe(broker, settings, worker)
            try:
                await broker.connect()
                await declare(broker, settings)
                await broker.start()
                yield
            finally:
                await broker.stop()
    finally:
        await engine.dispose()


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
async def health():
    worker = app.state.worker
    return {"status": "ok", "active": worker.active, "version": worker.forecast.version}


if __name__ == "__main__":
    uvicorn.run(app, port=get_settings().worker_port, access_log=False)
