import asyncio
import secrets
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

import pytest
from faststream.rabbit import TestRabbitBroker as RabbitTest
from testcontainers.community.rabbitmq import RabbitMqContainer

from app.config import Settings
from app.forecast import ForecastInput
from app.source import deliver
from app.tasks import Publisher, Task, broker_for, queues
from app.worker import Worker, subscribe

BODY = ForecastInput.model_config["json_schema_extra"]["examples"][0]


@pytest.mark.parametrize("bad", [False, True])
async def test_handling(bad):
    settings = Settings(rabbit_url="amqp://localhost/", inference_ms=0, attempts=1)
    broker = broker_for(settings)
    task = Task(inputs=BODY)
    db = AsyncMock()
    db.failed.return_value = 1
    forecast = Mock()
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = Worker(settings, db, forecast, pool)
        subscribe(broker, settings, worker)
        async with RabbitTest(broker):
            await broker.publish(
                {"invalid": True} if bad else task.model_dump(mode="json"),
                queue=queues(settings)[0],
            )
    if bad:
        db.failed.assert_awaited_once()
        forecast.predict.assert_not_called()
    else:
        db.complete.assert_awaited_once_with(task, forecast.predict.return_value)
        forecast.predict.assert_called_once_with(task.inputs)


async def test_retry_and_ack_order():
    settings = Settings(inference_ms=0, attempts=2)
    task = Task(inputs=BODY)
    msg = AsyncMock()
    msg.body = task.model_dump_json().encode()
    forecast = Mock()
    forecast.predict.side_effect = ValueError
    db = AsyncMock()
    db.failed.side_effect = [1, 2]
    worker = Worker(settings, db, forecast, None)
    await worker.process(msg)
    msg.reject.assert_awaited_once_with(requeue=True)
    await worker.process(msg)
    msg.reject.assert_awaited_with(requeue=False)
    msg.ack.assert_not_awaited()
    events = []
    db.complete.side_effect = lambda *_: events.append("commit")
    msg.ack.side_effect = lambda: events.append("ack")
    forecast.predict.side_effect = None
    await worker.process(msg)
    assert events == ["commit", "ack"]


async def test_repeat_same_task(monkeypatch):
    sender = AsyncMock()
    sender.send.side_effect = [False, False, True]
    pause = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", pause)
    task = Task(inputs=BODY)
    await deliver(sender, task)
    assert all(c.args[0] is task for c in sender.send.await_args_list)
    assert [c.args for c in pause.await_args_list] == [(0.01,), (0.02,)]


async def test_overflow_rabbitmq(app, client):
    pwd = secrets.token_hex(12)
    with RabbitMqContainer(
        "rabbitmq:4.1-management-alpine", username="test", password=pwd
    ) as rabbit:
        host = rabbit.get_container_host_ip()
        port = rabbit.get_exposed_port(5672)
        settings = Settings(rabbit_url=f"amqp://test:{pwd}@{host}:{port}/", queue_limit=1)
        async with Publisher(settings) as sender:
            app.state.publisher = sender
            app.state.storage = AsyncMock()
            first = Task(inputs=BODY)
            assert await sender.send(first)
            async with asyncio.timeout(2):
                response = await client.post("/api/v1/tasks", json=BODY)
            assert response.status_code == 503
            assert "retry-after" in response.headers
            app.state.storage.pending.assert_not_awaited()
            second = Task(inputs=BODY)
            pending = asyncio.create_task(deliver(sender, second))
            await asyncio.sleep(0.1)
            assert not pending.done()
            item = await sender.channel_queue.get(timeout=2)
            assert Task.model_validate_json(item.body) == first
            await item.ack()
            await asyncio.wait_for(pending, 2)
            item = await sender.channel_queue.get(timeout=2)
            assert Task.model_validate_json(item.body) == second
            await item.ack()
