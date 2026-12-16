import asyncio
import os
import socket
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import psutil
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricExportResult, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from app.logging_config import setup_logging

propagator = TraceContextTextMapPropagator()


def failure(exc):
    span = trace.get_current_span()
    span.set_status(trace.StatusCode.ERROR, type(exc).__name__)
    span.record_exception(exc)


def buckets(delay_ms):
    base = max(delay_ms / 1000, 0.01)
    return sorted({round(base * x, 5) for x in (0.25, 0.5, 0.9, 1, 1.05, 1.1, 1.25, 1.5, 2, 4, 8)})


def collector_available():
    host = urlsplit(os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]).hostname
    try:
        socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    return True


class TraceExporter(OTLPSpanExporter):
    def export(self, spans):
        if not collector_available():
            return SpanExportResult.FAILURE
        return super().export(spans)


class MetricExporter(OTLPMetricExporter):
    def export(self, metrics_data, **kwargs):
        if not collector_available():
            return MetricExportResult.FAILURE
        return super().export(metrics_data, **kwargs)


class Instruments:
    def __init__(self):
        self.attach(trace.NoOpTracerProvider(), metrics.NoOpMeterProvider())

    def attach(self, traces, meters):
        self.tracer = traces.get_tracer("app")
        meter = meters.get_meter("app")
        self.requests = meter.create_counter("api_requests")
        self.response = meter.create_histogram("api_response_seconds")
        self.published = meter.create_counter("source_published")
        self.rejected = meter.create_counter("source_rejected")
        self.wait = meter.create_counter("source_wait_seconds")
        self.processed = meter.create_counter("worker_tasks")
        self.active = meter.create_up_down_counter("worker_active")
        self.retries = meter.create_counter("worker_redeliveries")
        self.inference = meter.create_histogram("worker_inference_seconds")
        self.duration = meter.create_histogram("task_duration_seconds")
        self.limit = meter.create_gauge("pipeline_queue_limit")
        process = psutil.Process()
        meter.create_observable_gauge(
            "pipeline_rss_bytes",
            callbacks=[lambda _: [metrics.Observation(process.memory_info().rss)]],
        )


tel = Instruments()


@asynccontextmanager
async def monitor(settings, service):
    setup_logging(settings.log_level, service)
    if os.getenv("OTEL_SDK_DISABLED", "false").lower() == "true" or not os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    ):
        yield
        return
    resource = Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME", service),
            "service.version": os.getenv("OTEL_SERVICE_VERSION", settings.git_sha),
            "service.instance.id": os.getenv("OTEL_SERVICE_INSTANCE_ID")
            or os.getenv("HOSTNAME", service),
            "deployment.environment.name": os.getenv("OTEL_ENVIRONMENT", "dev"),
        }
    )
    traces = TracerProvider(resource=resource, shutdown_on_exit=False)
    traces.add_span_processor(BatchSpanProcessor(TraceExporter()))
    reader = PeriodicExportingMetricReader(MetricExporter())
    views = [
        View(instrument_name=name, aggregation=ExplicitBucketHistogramAggregation(bounds))
        for name, bounds in [
            ("worker_inference_seconds", buckets(settings.inference_ms)),
            ("api_response_seconds", [0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]),
            ("task_duration_seconds", [0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 60]),
        ]
    ]
    meters = MeterProvider(
        resource=resource, metric_readers=[reader], views=views, shutdown_on_exit=False
    )
    tel.attach(traces, meters)
    if service == "api":
        tel.limit.set(settings.queue_limit)
    elif service == "source":
        tel.published.add(0)
        tel.rejected.add(0)
        tel.wait.add(0)
    else:
        tel.active.add(0)
        tel.retries.add(0)
    try:
        yield
    finally:
        await asyncio.gather(asyncio.to_thread(meters.shutdown), asyncio.to_thread(traces.shutdown))
        tel.attach(trace.NoOpTracerProvider(), metrics.NoOpMeterProvider())
