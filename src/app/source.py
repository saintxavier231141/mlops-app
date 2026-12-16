import argparse
import asyncio
import logging
import time
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.config import get_settings
from app.forecast import ForecastInput
from app.logging_config import bind_task
from app.tasks import Publisher, Task
from app.telemetry import monitor, tel

logger = logging.getLogger(__name__)


async def deliver(publisher, task):
    delay = 0.01
    while not await publisher.send(task):
        tel.rejected.add(1)
        with tel.tracer.start_as_current_span("source.wait", attributes={"delay_ms": delay * 1000}):
            logger.warning("source paused", extra={"delay_ms": delay * 1000})
            started = time.monotonic()
            await asyncio.sleep(delay)
            tel.wait.add(time.monotonic() - started)
        delay = min(delay * 2, 0.25)


async def send_file(path, batch, repeat=1, invalid=False):
    settings = get_settings()
    async with monitor(settings, "source"), Publisher(settings) as publisher:
        logger.info("batch started", extra={"batch": batch})
        row = 0
        if invalid:
            key = uuid5(NAMESPACE_URL, f"{batch}/invalid")
            with (
                bind_task(key),
                tel.tracer.start_as_current_span(
                    "source.invalid", attributes={"task_id": str(key)}
                ),
            ):
                if not await publisher.publish(key, {"id": str(key)}):
                    raise RuntimeError("Publication rejected")
                logger.info("invalid message published")
            return
        for _ in range(repeat):
            with path.open(encoding="utf-8-sig") as file:
                for line in file:
                    row += 1
                    key = uuid5(NAMESPACE_URL, f"{batch}/{row}")
                    with (
                        bind_task(key),
                        tel.tracer.start_as_current_span(
                            "source.row", attributes={"task_id": str(key), "row": row}
                        ),
                    ):
                        try:
                            payload = ForecastInput.model_validate_json(line)
                        except ValueError:
                            raise ValueError(f"Invalid row {row}") from None
                        await deliver(publisher, Task(id=key, inputs=payload))
                        tel.published.add(1)
                        logger.info("published", extra={"row": row, "batch": batch})
        logger.info("batch complete", extra={"batch": batch, "count": row})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--invalid", action="store_true")
    args = parser.parse_args()
    asyncio.run(send_file(args.path, args.batch, args.repeat, args.invalid))
