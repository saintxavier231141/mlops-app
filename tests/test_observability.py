import asyncio
import json
import logging
import secrets
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from asyncpg.exceptions import PostgresError
from opentelemetry import trace
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pamqp.commands import Basic
from sqlalchemy.exc import SQLAlchemyError
from testcontainers.core.container import DockerContainer

from app import source, telemetry, worker
from app.config import Settings
from app.db import create_engine
from app.forecast import ForecastInput, ForecastOutput
from app.logging_config import JsonFormatter, bind_task, task_id
from app.storage import Storage
from app.tasks import Publisher, Task
from app.telemetry import monitor, tel
from app.worker import Worker

BODY = ForecastInput.model_config["json_schema_extra"]["examples"][0]


@pytest.fixture
async def capture(monkeypatch):
    spans = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    monkeypatch.setattr(telemetry, "TraceExporter", lambda: spans)
    monkeypatch.setattr(telemetry, "MetricExporter", Mock)
    monkeypatch.setattr(telemetry, "PeriodicExportingMetricReader", lambda _: reader)
    monkeypatch.setattr(telemetry, "setup_logging", Mock())
    async with monitor(Settings(), "worker"):
        yield spans, reader


def get_spans(capture):
    capture[0].force_flush()
    tel.tracer.span_processor.force_flush()
    return capture[0].get_finished_spans()


def delivery(body, headers, redelivered=False):
    return SimpleNamespace(
        body=body,
        headers=headers,
        raw_message=SimpleNamespace(redelivered=redelivered),
        ack=AsyncMock(),
        reject=AsyncMock(),
    )


async def test_whole_trace(capture, app, client):
    config = Settings(inference_ms=0, rabbit_url="amqp://localhost/")
    db = AsyncMock()
    publisher = Publisher(config)
    publisher.broker = AsyncMock()
    publisher.broker.publish.return_value = Basic.Ack()
    app.state.publisher = publisher
    app.state.storage = db
    response = await client.post("/api/v1/tasks", json=BODY)
    key = response.json()["id"]
    call = publisher.broker.publish.await_args
    headers = call.kwargs["headers"]
    assert key == headers["task_id"] == call.kwargs["correlation_id"]
    assert response.headers["X-Trace-ID"] in headers["traceparent"]
    msg = delivery(json.dumps(call.args[0]).encode(), headers)

    def predict(_):
        assert task_id.get() == key
        trace.get_current_span().add_event("predict")
        return 12

    model = SimpleNamespace(predict=predict, version="7")
    await Worker(config, db, model, None).process(msg)
    msg.ack.assert_awaited_once()
    assert task_id.get() is None
    spans = {s.name: s for s in get_spans(capture)}
    assert len({s.context.trace_id for s in spans.values()}) == 1
    for name, parent in [
        ("publish", "POST /api/v1/tasks"),
        ("process", "publish"),
        ("inference", "process"),
        ("db.write", "process"),
    ]:
        assert spans[name].parent.span_id == spans[parent].context.span_id
    assert spans["inference"].events[0].name == "predict"
    assert spans["inference"].attributes["model.version"] == "7"
    assert spans["process"].attributes["queue.wait_ms"] >= 0
    data = capture[1].get_metrics_data()
    series = {m.name: m for m in data.resource_metrics[0].scope_metrics[0].metrics}
    assert series["worker_inference_seconds"].data.data_points[0].count == 1
    assert series["worker_active"].data.data_points[0].value == 0
    assert all("task_id" not in p.attributes for m in series.values() for p in m.data.data_points)


async def test_retries(capture, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    db = AsyncMock()
    db.read.side_effect = [{"failures": 1}, {"failures": 2}]
    db.failed.side_effect = [1, 2, 3]
    handler = Worker(Settings(), db, Mock(), None)
    hdr = {"task_id": str(uuid4())}
    with tel.tracer.start_as_current_span("publish"):
        telemetry.propagator.inject(hdr)
    for n in range(3):
        msg = delivery(b"{}", hdr, n > 0)
        await handler.process(msg)
        msg.reject.assert_awaited_once_with(requeue=n < 2)
    spans = [s for s in get_spans(capture) if s.name == "process"]
    assert len({s.context.trace_id for s in spans}) == 1
    assert [s.attributes["attempt"] for s in spans] == [1, 2, 3]
    assert all(s.status.status_code == trace.StatusCode.ERROR for s in spans)
    assert spans[-1].events[-1].name == "dead_letter"


async def test_storage_outage(capture, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    db = AsyncMock()
    db.complete.side_effect = SQLAlchemyError()
    msg = delivery(Task(inputs=BODY).model_dump_json().encode(), {})
    await Worker(Settings(), db, Mock(), None).process(msg)
    msg.reject.assert_awaited_once_with(requeue=True)
    msg.ack.assert_not_awaited()


async def test_logging_context(capture):
    rec = logging.LogRecord(
        "app", logging.INFO, __file__, 1, "amqp://test:private@host/ token=private", (), None
    )
    fmt = JsonFormatter()
    with bind_task("key"), tel.tracer.start_as_current_span("test") as span:
        line = fmt.format(rec)
        assert "private" not in line
        data = json.loads(line)
        assert data["task_id"] == "key"
        assert data["trace_id"] == trace.format_trace_id(span.get_span_context().trace_id)
        assert data["span_id"] == trace.format_span_id(span.get_span_context().span_id)
    assert "task_id" not in json.loads(fmt.format(rec))


async def test_source_rows(tmp_path, monkeypatch):
    f = tmp_path / "data.jsonl"
    f.write_text(json.dumps(BODY))
    factory = Mock()
    manager = AsyncMock()
    factory.return_value = manager
    sender = manager.__aenter__.return_value
    sender.send.side_effect = [False, True, True]
    monkeypatch.setattr(source, "Publisher", factory)
    await source.send_file(f, "test", 2)
    sent = [c.args[0].id for c in sender.send.await_args_list]
    assert sent[0] == sent[1] != sent[2]
    await source.send_file(f, "bad", invalid=True)
    sender.publish.assert_awaited_once()
    f.write_text("{}")
    with pytest.raises(ValueError, match="Invalid row 1"):
        await source.send_file(f, "bad")


async def test_collector_unavailable(monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setattr(telemetry, "setup_logging", Mock())
    monkeypatch.setattr(socket, "getaddrinfo", Mock(side_effect=socket.gaierror()))
    assert not telemetry.collector_available()
    for service in ("api", "source"):
        async with monitor(Settings(), service):
            with tel.tracer.start_as_current_span("publish"):
                tel.published.add(1)


async def test_worker_lifetime(monkeypatch):
    broker = AsyncMock()
    broker.subscriber = Mock()
    engine = AsyncMock()
    monkeypatch.setattr(worker, "get_settings", lambda: Settings(tracking_uri="http://localhost"))
    monkeypatch.setattr(worker, "load_forecast", lambda _: SimpleNamespace(version="4"))
    monkeypatch.setattr(worker, "create_engine", lambda _: engine)
    monkeypatch.setattr(worker, "Storage", lambda _: AsyncMock())
    monkeypatch.setattr(worker, "broker_for", lambda _: broker)
    async with worker.lifespan(worker.app):
        assert await worker.health() == {"status": "ok", "version": "4", "active": 0}
    broker.stop.assert_awaited_once()
    engine.dispose.assert_awaited_once()


async def test_storage():
    pwd = secrets.token_hex(16)
    container = DockerContainer("postgres:16.4-alpine").with_exposed_ports(5432)
    container.with_env("POSTGRES_PASSWORD", pwd)
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5432)
        engine = create_engine(f"postgresql+asyncpg://postgres:{pwd}@{host}:{port}/postgres")
        try:
            db = Storage(engine)
            async with asyncio.timeout(45):
                while True:
                    try:
                        await db.init()
                        break
                    except (OSError, SQLAlchemyError, PostgresError):
                        await asyncio.sleep(0.25)
            item = Task(inputs=BODY)
            await db.pending(item)
            assert (await db.read(item.id))["status"] == "PENDING"
            for n in [1, 2]:
                assert await db.failed(item.id, item.created, 2) == n
            assert (await db.read(item.id))["status"] == "FAILED"
            result = ForecastOutput(
                predicted_sales=10, model_name="m", model_version="4", run_id=None
            )
            await db.complete(item, result)
            await db.pending(item)
            await db.complete(item, result.model_copy(update={"predicted_sales": 11}))
            assert await db.failed(item.id, item.created, 2) is None
            row = await db.read(item.id)
            assert row["status"] == "DONE" and row["result"]["predicted_sales"] == 10
        finally:
            await engine.dispose()


async def test_declaring_queue_failure():
    publisher = Publisher(Settings(rabbit_url="amqp://localhost/"))
    publisher.broker = AsyncMock()
    publisher.broker.declare_queue.side_effect = OSError()
    with pytest.raises(OSError):
        async with publisher:
            pytest.fail("Should not publish")
    publisher.broker.stop.assert_awaited_once()


async def test_timeout_and_refusal(capture):
    publisher = Publisher(Settings(rabbit_url="amqp://localhost/"))
    publisher.broker = AsyncMock()
    publisher.broker.publish.side_effect = [TimeoutError(), Basic.Nack()]
    for _ in range(2):
        assert not await publisher.send(Task(inputs=BODY))
    assert all(s.status.status_code == trace.StatusCode.ERROR for s in get_spans(capture))


async def test_http_overload_trace(capture, client):
    response = await client.post("/api/v1/tasks", json=BODY)
    assert response.status_code == 503
    span = get_spans(capture)[0]
    assert span.status.status_code == trace.StatusCode.ERROR
    assert span.events[0].name == "exception"
    assert response.headers["X-Trace-ID"] == trace.format_trace_id(span.context.trace_id)


async def test_already_completed(capture):
    db = AsyncMock()
    db.failed.return_value = None
    handler = Worker(Settings(), db, Mock(), None)
    msg = delivery(b"{}", {"task_id": "bad"}, True)
    db.read.return_value = None
    await handler.process(msg)
    msg.ack.assert_awaited_once()
    msg.reject.assert_not_awaited()


async def test_sdk_disabled(monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setattr(telemetry, "setup_logging", Mock())
    async with monitor(Settings(), "api"):
        with tel.tracer.start_as_current_span("test") as span:
            assert not span.is_recording()


def test_buckets_follow_delay():
    assert 0.25 in telemetry.buckets(250)
    assert telemetry.buckets(500) == [x * 2 for x in telemetry.buckets(250)]
    assert min(telemetry.buckets(0)) > 0
