import asyncio
import logging
import time
from uuid import UUID, uuid4

from aio_pika.exceptions import AMQPError
from faststream.rabbit import Channel, RabbitBroker, RabbitQueue
from opentelemetry import trace
from pamqp.commands import Basic
from pydantic import BaseModel, Field

from app.config import Settings
from app.forecast import ForecastInput, ForecastOutput
from app.telemetry import failure, propagator, tel

logger = logging.getLogger(__name__)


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
        return await self.publish(task.id, task.model_dump(mode="json"))

    async def publish(self, key, body):
        attrs = {"task_id": str(key), "messaging.destination.name": self.queue.name}
        with tel.tracer.start_as_current_span(
            "publish", kind=trace.SpanKind.PRODUCER, attributes=attrs
        ):
            headers = {"task_id": str(key), "published_ns": str(time.time_ns())}
            propagator.inject(headers)
            try:
                async with asyncio.timeout(self.timeout):
                    receipt = await self.broker.publish(
                        body,
                        queue=self.queue,
                        mandatory=True,
                        persist=True,
                        message_id=str(key),
                        correlation_id=str(key),
                        headers=headers,
                        timeout=self.timeout,
                    )
                if isinstance(receipt, Basic.Ack):
                    return True
                failure(RuntimeError("Publish rejected"))
            except (AMQPError, OSError) as exc:
                failure(RuntimeError(type(exc).__name__))
            logger.warning("publication rejected", extra={"queue": self.queue.name})
            return False
