import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import psutil
import requests
from sqlalchemy import extract, select

from app.config import get_settings
from app.db import create_engine
from app.storage import Storage, tasks
from app.tasks import Publisher, Task, queues

OUT = Path(__file__).parent
ROWS = 200
DELAY = 150
SAMPLE = Path("/input/tasks.jsonl").read_text().splitlines()


async def wait_for(check, seconds=75):
    async with asyncio.timeout(seconds):
        while True:
            if value := await check():
                return value
            await asyncio.sleep(0.1)


async def health(port):
    try:
        response = await asyncio.to_thread(
            requests.get, f"http://127.0.0.1:{port}/healthz", timeout=1
        )
        return response.json()
    except requests.RequestException:
        return None


async def spawn(settings, port, api=False):
    cmd = (
        ["uvicorn", "app.main:app", "--port", str(port)] if api else ["python", "-m", "app.worker"]
    )
    env = dict(
        os.environ,
        APP_WORKER_PORT=str(port),
        APP_QUEUE=settings.queue,
        APP_QUEUE_LIMIT=str(settings.queue_limit),
        APP_CONCURRENCY=str(settings.concurrency),
        APP_PREFETCH=str(settings.slots),
        APP_INFERENCE_MS=str(settings.inference_ms),
    )
    proc = await asyncio.create_subprocess_exec(*cmd, env=env)

    async def ready():
        if proc.returncode is not None:
            raise RuntimeError(proc.returncode)
        return await health(port)

    await wait_for(ready)
    return proc


async def stop(proc):
    if proc.returncode is None:
        proc.terminate()
    await asyncio.wait_for(proc.wait(), 65)


def memory(proc):
    try:
        return round(psutil.Process(proc.pid).memory_info().rss / 2**20, 2)
    except psutil.NoSuchProcess:
        return 0


async def publish(batch, path, settings, progress):
    env = dict(os.environ, APP_QUEUE=settings.queue, APP_QUEUE_LIMIT=str(settings.queue_limit))
    proc = await asyncio.create_subprocess_exec(
        "python",
        "-m",
        "app.source",
        str(path),
        "--batch",
        batch,
        env=env,
        stdout=asyncio.subprocess.PIPE,
    )
    progress["pid"] = proc
    async for line in proc.stdout:
        event = json.loads(line)
        if event["msg"] != "published":
            continue
        progress["sent"] = event["row"]
        progress["last"] = time.monotonic()
    if await proc.wait():
        raise RuntimeError("Source failed")


async def scenario(store, tag, limit, prefetch, n):
    batch = uuid4().hex
    settings = get_settings().model_copy(
        update=dict(
            queue=f"bench.{batch}",
            queue_limit=limit,
            prefetch=prefetch,
            inference_ms=DELAY,
            concurrency=2,
        )
    )
    print(tag, batch, flush=True)
    ids = [uuid5(NAMESPACE_URL, f"{batch}/{i + 1}") for i in range(ROWS)]
    path = Path(tempfile.gettempdir()) / f"{batch}.jsonl"
    path.write_text("\n".join(SAMPLE[i % len(SAMPLE)] for i in range(ROWS)))
    workers = []
    try:
        for i in range(n):
            workers.append(await spawn(settings, 8100 + i))
        async with Publisher(settings) as sender:
            dead = await sender.broker.declare_queue(queues(settings)[1])
            rows = []
            progress = {"sent": 0}
            latency = extract("epoch", tasks.c.updated) - tasks.c.created
            query = select(latency).where(tasks.c.id.in_(ids), tasks.c.status == "DONE")
            start = time.monotonic()
            source = asyncio.create_task(publish(batch, path, settings, progress))
            async with asyncio.timeout(110):
                while True:
                    if source.done():
                        await source
                    ready = (await sender.channel_queue.declare()).message_count
                    async with store.engine.connect() as conn:
                        times = sorted((await conn.execute(query)).scalars())
                    elapsed = time.monotonic() - start
                    done = len(times)
                    row = dict(
                        t=round(elapsed, 3),
                        ready=ready,
                        done=done,
                        sent=progress["sent"],
                        worker_mb=round(sum(memory(p) for p in workers), 2),
                        source_mb=memory(progress["pid"]) if "pid" in progress else 0,
                        mean_s=round(sum(times) / done, 4) if done else 0,
                        p95_s=round(times[int(0.95 * (done - 1))], 4) if done else 0,
                    )
                    rows.append(row)
                    if done == ROWS:
                        break
                    await asyncio.sleep(0.25)
            await source
            if (await dead.declare()).message_count or rows[-1]["sent"] != ROWS:
                raise RuntimeError("Lost tasks")
            if limit and max(x["ready"] for x in rows) > limit:
                raise RuntimeError("Overflow")
            summary = {
                "mode": tag,
                "limit": limit,
                "prefetch": prefetch,
                "workers": n,
                "tasks": ROWS,
                "delay_ms": DELAY,
                "sent_s": round(progress["last"] - start, 3),
                "duration": row["t"],
                "max_ready": max(x["ready"] for x in rows),
                "worker_mb": max(x["worker_mb"] for x in rows),
                "source_mb": max(x["source_mb"] for x in rows),
                "mean_s": row["mean_s"],
                "p95_s": row["p95_s"],
            }
            print(summary, flush=True)
            (OUT / f"{tag}.json").write_text(
                json.dumps({"summary": summary, "samples": rows}) + "\n"
            )
            return summary
    finally:
        for proc in workers:
            await stop(proc)


async def reliability(store):
    settings = get_settings().model_copy(
        update=dict(
            queue=f"check.{uuid4().hex}",
            queue_limit=2,
            prefetch=2,
            inference_ms=1500,
            concurrency=2,
        )
    )
    payload = json.loads(SAMPLE[0])
    one, two = Task(inputs=payload), Task(inputs=payload)
    api = await spawn(settings, 8190, True)
    workers = []

    async def active():
        response = await health(8100)
        return response if response and response["active"] == 2 else None

    async def completed():
        a, b = await store.read(one.id), await store.read(two.id)
        return a and b and a["status"] == b["status"] == "DONE"

    try:
        async with Publisher(settings) as sender:
            dead = await sender.broker.declare_queue(queues(settings)[1])
            if not (await sender.send(one) and await sender.send(two)):
                raise RuntimeError("Initialization")
            start = time.monotonic()
            resp = await asyncio.to_thread(
                requests.post, "http://127.0.0.1:8190/api/v1/tasks", json=payload, timeout=2
            )
            elapsed = round((time.monotonic() - start) * 1000, 1)
            if resp.status_code != 503 or resp.headers.get("Retry-After") != "2":
                raise RuntimeError(resp.text)
            print("overload", resp.status_code, elapsed, "ms", flush=True)
            workers.append(await spawn(settings, 8100))
            check = await wait_for(active)
            await stop(workers[-1])
            if not await completed():
                raise RuntimeError("SIGTERM")
            print("SIGTERM", check, "done", flush=True)
            old = await store.read(one.id)
            two = Task(inputs=payload)
            await sender.send(one)
            await sender.send(two)
            workers.append(await spawn(settings, 8100))
            await wait_for(active)
            workers[-1].kill()
            await workers[-1].wait()
            workers.append(await spawn(settings, 8100))
            await wait_for(completed)
            if old["updated"] != (await store.read(one.id))["updated"]:
                raise RuntimeError("Duplicate")
            print("SIGKILL redelivery and deduplication OK", flush=True)
            await sender.broker.publish({"invalid": uuid4().hex}, queue=sender.queue, persist=True)

            async def rejected():
                return (await dead.declare()).message_count

            await wait_for(rejected, 12)
            msg = await dead.get(timeout=2)
            key = uuid5(NAMESPACE_URL, msg.body.hex())
            failed = await store.read(key)
            if failed["failures"] != settings.attempts or failed["status"] != "FAILED":
                raise RuntimeError("DLQ")
            await msg.ack()
            print("DLQ", failed["failures"], flush=True)
            return {
                "status": resp.status_code,
                "retry_after": resp.headers["Retry-After"],
                "response_ms": elapsed,
                "sigterm": check,
                "redelivery": True,
                "dedupe": True,
                "attempts": failed["failures"],
            }
    finally:
        for proc in [*workers, api]:
            await stop(proc)


async def main():
    engine = create_engine(get_settings().database_url)
    store = Storage(engine)
    await store.init()
    try:
        for case in [
            ("unlimited", 0, 0, 1),
            ("prefetch", 0, 2, 1),
            ("bounded", 30, 2, 1),
            ("double", 30, 2, 2),
        ]:
            if len(sys.argv) == 1 or case[0] in sys.argv:
                await scenario(store, *case)
        if len(sys.argv) == 1 or "checks" in sys.argv:
            checks = await reliability(store)
            (OUT / "checks.json").write_text(json.dumps(checks) + "\n")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
