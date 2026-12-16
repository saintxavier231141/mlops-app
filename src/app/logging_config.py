import json
import logging
import os
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from opentelemetry import trace

task_id = ContextVar("task_id", default=None)
_reserved = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime", "color_message"}
_credentials = re.compile(r"([a-z][\w+.-]*://)[^/\s@]+@", re.I)
_secrets = re.compile(r"(?i)(password|passwd|secret|token)([=:]\s*)[^\s&,;\"\\]+")


@contextmanager
def bind_task(key):
    token = task_id.set(str(key) if key else None)
    try:
        yield
    finally:
        task_id.reset(token)


def redact(text):
    return _secrets.sub(r"\1\2***", _credentials.sub(r"\1***@", text))


class JsonFormatter(logging.Formatter):
    def __init__(self, service="api"):
        super().__init__()
        self.service = os.getenv("OTEL_SERVICE_NAME", service)
        self.instance = os.getenv("OTEL_SERVICE_INSTANCE_ID") or os.getenv("HOSTNAME", service)
        self.env = os.getenv("OTEL_ENVIRONMENT", "dev")

    def format(self, record):
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "service": self.service,
            "instance": self.instance,
            "env": self.env,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _reserved and not key.startswith("_"):
                payload[key] = (
                    "***"
                    if key.lower() in {"password", "secret", "authorization", "token", "passwd"}
                    else value
                )
        if task_id.get():
            payload["task_id"] = task_id.get()
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            payload.update(
                trace_id=trace.format_trace_id(ctx.trace_id),
                span_id=trace.format_span_id(ctx.span_id),
            )
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return redact(json.dumps(payload, ensure_ascii=False, default=str))


def setup_logging(level="INFO", service="api"):
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", level).upper())
    logging.captureWarnings(True)
    for name in ("uvicorn", "uvicorn.error", "faststream", "mlflow", "aio_pika", "aiormq"):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = True
        logger.setLevel(logging.NOTSET)
    logging.getLogger("uvicorn.access").disabled = True
