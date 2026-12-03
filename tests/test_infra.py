import json
import logging

from app.logging_config import JsonFormatter
from app.main import create_app


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    record.request_id = "r1"
    line = json.loads(JsonFormatter().format(record))
    assert line["msg"] == "hello world"
    assert line["level"] == "INFO"
    assert line["request_id"] == "r1"


def test_json_formatter_includes_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = logging.LogRecord("app", logging.ERROR, __file__, 1, "fail", (), sys.exc_info())
    line = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in line["exc"]


async def test_lifespan_creates_and_disposes_engine() -> None:
    app = create_app()
    async with app.router.lifespan_context(app):
        assert app.state.engine is not None
