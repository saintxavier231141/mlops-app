import asyncio
import time
from collections import deque
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.agent import Message, respond

router = APIRouter()
assets = Path(__file__).parent.parent / "web"
times: deque[float] = deque()
gate = asyncio.Semaphore(2)
policy = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
    "object-src 'none'; form-action 'none'",
}


@router.get("/", include_in_schema=False)
@router.get("/chat", include_in_schema=False)
async def page():
    return FileResponse(assets / "index.html", headers=policy)


@router.get("/chat.css", include_in_schema=False)
async def css():
    return FileResponse(assets / "chat.css", headers=policy)


@router.get("/chat.js", include_in_schema=False)
async def script():
    return FileResponse(assets / "chat.js", headers=policy)


@router.post("/api/v1/chat")
async def chat(message: Message, request: Request):
    origin = request.headers.get("origin")
    if request.url.hostname not in ("127.0.0.1", "localhost", "test") or (
        origin and origin != f"{request.url.scheme}://{request.url.netloc}"
    ):
        raise HTTPException(403, "Откройте чат на этом компьютере.")
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "Требуется JSON.")
    now = time.monotonic()
    while times and now - times[0] >= 60:
        times.popleft()
    if len(times) >= 15 or gate.locked():
        raise HTTPException(429, "Слишком много запросов. Повторите через минуту.")
    times.append(now)
    try:
        async with gate, httpx.AsyncClient(timeout=45, trust_env=False) as client:
            return await respond(client, message)
    except httpx.TimeoutException:
        raise HTTPException(504, "Истекло время ожидания. Повторите вопрос.") from None
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        raise HTTPException(
            502, "Расчёт недоступен. Проверьте воркер и подключение к OpenAI."
        ) from None
