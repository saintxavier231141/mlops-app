import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

from app import agent
from app.api import chat

BODY = agent.ForecastInput.model_config["json_schema_extra"]["examples"][0]


@pytest.fixture(autouse=True)
def reset_quota():
    chat.times.clear()


def command(name, **args):
    return {"type": "function_call", "name": name, "arguments": json.dumps(args)}


async def test_chat_assets(client):
    for path in ["/", "/chat", "/chat.js", "/chat.css"]:
        response = await client.get(path)
        assert response.status_code == 200
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert "Authorization" not in response.text
        assert "OPENAI_API_KEY" not in response.text


async def test_price_followup_and_privacy(tmp_path, monkeypatch):
    file = tmp_path / "local"
    file.write_text("test-only")
    monkeypatch.setattr(agent, "KEY_FILE", file)
    commands = iter(
        [
            command("price", percent=15),
            command("stock", units=50),
            command("price", absolute=5, target="CatBoost"),
            command("compare"),
            command("explain", answer="Показатель ошибки"),
        ]
    )
    seen = []

    def handler(req):
        data = json.loads(req.content)
        if req.url.host == "api.openai.com":
            assert data["store"] is False
            assert data["parallel_tool_calls"] is False
            assert data["input"] == "question"
            assert "active_days_28" not in req.content.decode()
            assert "test-only" not in req.content.decode()
            assert "authorization" in req.headers
            return httpx.Response(200, json={"output": [next(commands)]})
        assert req.url.host == "worker"
        assert "authorization" not in req.headers
        seen.append(data)
        return httpx.Response(200, json={"answer": "OK", "rows": []})

    state = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for i in range(5):
            r = await agent.respond(
                client, agent.Message(question="question", inputs=BODY, **state)
            )
            if i < 4:
                state = {k: r[k] for k in ("price", "target", "stock")}
                state["previous"] = r["action"]
            else:
                assert r["answer"] == "Показатель ошибки"
    assert seen[0]["price"] == 2.88
    assert seen[1]["price"] == 2.88
    assert seen[1]["stock"] == 50
    assert seen[2]["price"] == 5
    assert seen[3]["target"] == "CatBoost"
    assert seen[3]["stock"] == 50


@pytest.mark.parametrize(
    ("code", "expected"), [(401, 503), (403, 503), (429, 503), (500, 502), (200, 502)]
)
async def test_api_errors(monkeypatch, client, code, expected):
    def handler(request):
        return httpx.Response(code, json={"output": [command("unknown")], "secret": "private"})

    monkeypatch.setattr(agent, "read_key", lambda: "test-only")
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler))
    )
    r = await client.post("/api/v1/chat", json={"question": "Прогноз", "inputs": BODY})
    assert r.status_code == expected
    assert "private" not in r.text and "test-only" not in r.text


async def test_local_guards(client, monkeypatch, tmp_path):
    payload = {"question": "прогноз", "inputs": BODY}
    url = "/api/v1/chat"
    monkeypatch.setattr(agent, "KEY_FILE", tmp_path / "missing")
    assert (await client.post(url, json=payload)).status_code == 503
    assert (
        await client.post(url, json=payload, headers={"origin": "https://unrelated.invalid"})
    ).status_code == 403
    assert (await client.post(url, json={**payload, "question": "пароль=foo"})).status_code == 400
    assert (await client.post(url, json={**payload, "stock": -1})).status_code == 422
    assert (
        await client.post(url, json={**payload, "inputs": dict(BODY, sales_7=1000)})
    ).status_code == 422
    monkeypatch.setattr(chat, "respond", AsyncMock(side_effect=httpx.ReadTimeout("hidden")))
    assert (await client.post(url, json=payload)).status_code == 504
    chat.times.extend([chat.time.monotonic()] * 15)
    assert (await client.post(url, json=payload)).status_code == 429
    chat.times.clear()
    chat.times.append(0)
    monkeypatch.setattr(chat, "respond", AsyncMock(return_value={"answer": "ok"}))
    assert (await client.post(url, json=payload)).json() == {"answer": "ok"}


async def test_invalid_operation(monkeypatch):
    msg = agent.Message(question="?", inputs=BODY)
    monkeypatch.setattr(
        agent, "choose", AsyncMock(return_value=("price", agent.Arguments(absolute=5, percent=8)))
    )
    with pytest.raises(ValueError):
        await agent.respond(None, msg)
    monkeypatch.setattr(
        agent, "choose", AsyncMock(return_value=("price", agent.Arguments(percent=100)))
    )
    with pytest.raises(HTTPException):
        await agent.respond(None, msg.model_copy(update={"price": 10**8}))
