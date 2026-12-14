import asyncio
import time
from uuid import UUID, uuid4

from aio_pika.exceptions import AMQPError
from faststream.rabbit import Channel, RabbitBroker, RabbitQueue
from pamqp.commands import Basic
from pydantic import BaseModel, Field

from app.config import Settings
from app.forecast import ForecastInput, ForecastOutput


class Task(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    created: float = Field(default_factory=time.time)
    inputs: ForecastInput


class Status(BaseModel):
    id: UUID
    status: str
    result: ForecastOutput | None = None
    failures: int = 0


def queues(settings: Settings):
    name = f"{settings.queue}.{settings.queue_limit}"
    dead = RabbitQueue(name + ".dlq", durable=True)
    args = {"x-dead-letter-exchange": "", "x-dead-letter-routing-key": dead.name}
    if settings.queue_limit:
        args.update({"x-max-length": settings.queue_limit, "x-overflow": "reject-publish"})
    return RabbitQueue(name, durable=True, arguments=args), dead


def broker_for(settings: Settings):
    if not settings.rabbit_url:
        raise ValueError("APP_RABBIT_URL")
    return RabbitBroker(
        settings.rabbit_url,
        default_channel=Channel(
            prefetch_count=settings.slots, publisher_confirms=True, on_return_raises=True
        ),
        graceful_timeout=60,
        logger=None,
    )


async def declare(broker, settings):
    queue, dead = queues(settings)
    await broker.declare_queue(dead)
    return await broker.declare_queue(queue)


class Publisher:
    def __init__(self, settings):
        self.settings = settings
        self.broker = broker_for(settings)
        self.queue = queues(settings)[0]
        self.timeout = settings.publish_timeout

    async def __aenter__(self):
        await self.broker.connect()
        try:
            self.channel_queue = await declare(self.broker, self.settings)
        except Exception:
            await self.broker.stop()
            raise
        return self

    async def __aexit__(self, *args):
        await self.broker.stop()

    async def send(self, task):
        try:
            async with asyncio.timeout(self.timeout):
                receipt = await self.broker.publish(
                    task.model_dump(mode="json"),
                    queue=self.queue,
                    mandatory=True,
                    persist=True,
                    message_id=str(task.id),
                    timeout=self.timeout,
                )
            return isinstance(receipt, Basic.Ack)
        except (AMQPError, OSError):
            return False
