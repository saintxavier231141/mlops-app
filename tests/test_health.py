import asyncio

import pytest
from httpx import AsyncClient

from app.api import routes


async def test_health_ok(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_db_version(_engine: object) -> str:
        return "16.4"

    monkeypatch.setattr(routes, "fetch_db_version", fake_db_version)
    resp = await client.get("/api/v1/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    [pg] = body["components"]
    assert pg["name"] == "postgres"
    assert pg["status"] == "ok"
    assert pg["version"] == "16.4"
    assert pg["response_time_ms"] >= 0


async def test_health_db_down(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken_db(_engine: object) -> str:
        raise ConnectionRefusedError("db is down")

    monkeypatch.setattr(routes, "fetch_db_version", broken_db)
    resp = await client.get("/api/v1/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["components"][0]["status"] == "error"
    assert body["components"][0]["error"] == "ConnectionRefusedError"
    assert body["components"][0]["version"] is None


async def test_health_db_timeout(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_db(_engine: object) -> str:
        await asyncio.sleep(10)
        return "never"

    monkeypatch.setattr(routes, "fetch_db_version", slow_db)
    monkeypatch.setenv("APP_HEALTH_TIMEOUT_S", "0.05")
    routes.get_settings.cache_clear()
    try:
        resp = await client.get("/api/v1/health")
    finally:
        routes.get_settings.cache_clear()

    assert resp.status_code == 503
    assert resp.json()["components"][0]["error"] == "timeout"
