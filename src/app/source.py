import argparse
import asyncio
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.config import get_settings
from app.forecast import ForecastInput
from app.tasks import Publisher, Task


async def deliver(publisher, task):
    delay = 0.01
    while not await publisher.send(task):
        await asyncio.sleep(delay)
        delay = min(delay * 2, 0.25)


async def send_file(path, batch):
    async with Publisher(get_settings()) as publisher:
        with path.open(encoding="utf-8") as file:
            for index, line in enumerate(file, 1):
                payload = ForecastInput.model_validate_json(line)
                key = uuid5(NAMESPACE_URL, f"{batch}/{index}")
                task = Task(id=key, inputs=payload)
                await deliver(publisher, task)
                print(json.dumps({"id": str(key), "row": index}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    asyncio.run(send_file(args.path, args.batch))
