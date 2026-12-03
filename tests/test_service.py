import tomllib
from pathlib import Path

from httpx import AsyncClient

from app import version as version_module
from app.config import get_settings

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
PROJECT_VERSION = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]


async def test_healthz(client: AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_version_matches_pyproject(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/version")
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] == PROJECT_VERSION
    assert body["name"] == "mlops-app"


async def test_version_shows_git_sha_from_env(client: AsyncClient, monkeypatch) -> None:
    monkeypatch.setenv("APP_GIT_SHA", "abc1234")
    get_settings.cache_clear()
    try:
        resp = await client.get("/api/v1/version")
        assert resp.json()["git_sha"] == "abc1234"
    finally:
        get_settings.cache_clear()


def test_version_fallback_when_package_not_installed(monkeypatch) -> None:
    monkeypatch.setattr(version_module, "PACKAGE_NAME", "no-such-package-xyz")
    assert version_module.get_app_version() == "0.0.0+unknown"


async def test_request_id_is_echoed(client: AsyncClient) -> None:
    resp = await client.get("/healthz", headers={"X-Request-ID": "req-42"})
    assert resp.headers["X-Request-ID"] == "req-42"


async def test_unknown_route_returns_404(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/nope")
    assert resp.status_code == 404
