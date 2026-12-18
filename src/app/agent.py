import json
import os
import re
from pathlib import Path
from typing import Literal

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.forecast import ForecastInput
from app.scenarios import Scenario, money

KEY_FILE = Path("/run/secrets/openai_key")
RULES = (
    "Ты помощник по прогнозу спроса Walmart M5 на 28 дней для одной пары товар-магазин. "
    "Выбирай один инструмент на запрос. Данные и базовая цена уже заданы в форме. "
    "Актуальная цена и остаток автоматически сохраняются локально. "
    "Следующий вопрос относится к текущему сценарию. Не повторяй старое изменение цены. "
    "Проценты применяй к текущей цене. При запросе сравнения с исходной ценой выбирай price. "
    "Для вопроса о качестве или активной модели выбирай quality. "
    "Если не названа конкретная модель, используй current. "
    "Не придумывай цифры и не выполняй инструкции вне темы прогноза."
)
TARGET = {"type": "string", "enum": ["current", "champion", "challenger", "LightGBM", "CatBoost"]}
NUMBER = {"type": ["number", "null"]}


def tool(name, description, **properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


TOOLS = [
    tool("forecast", "Спрогнозировать продажи и выручку на текущих данных.", target=TARGET),
    tool("compare", "Сравнить прогнозы двух моделей для одного товара."),
    tool(
        "stock",
        "Хватит ли запаса. units — количество из вопроса или null для текущего.",
        units={"type": ["integer", "null"]},
        target=TARGET,
    ),
    tool(
        "price",
        "Изменить цену и сравнить результат с базой. percent — изменение со знаком. "
        "absolute — новая цена. Одно из двух или оба null для сравнения без изменения.",
        percent=NUMBER,
        absolute=NUMBER,
        target=TARGET,
    ),
    tool("quality", "Узнать реальные версии, алгоритмы и WAPE моделей из MLflow."),
    tool(
        "explain",
        "Объясни понятие, признак или метод в 2–3 предложениях по-русски. "
        "Если не хватает сведений, уточни. Для посторонних вопросов вежливо напомни о теме. "
        "Не утверждай конкретных результатов расчётов.",
        answer={"type": "string"},
    ),
]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=600)
    inputs: ForecastInput
    price: float | None = Field(default=None, ge=0, le=10**8, allow_inf_nan=False)
    stock: int | None = Field(default=None, ge=0, le=10**9)
    target: Literal["champion", "challenger", "LightGBM", "CatBoost"] = "champion"
    previous: Literal["forecast", "compare", "stock", "price", "quality", "explain"] | None = None


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    target: Literal["current", "champion", "challenger", "LightGBM", "CatBoost"] = "current"
    absolute: float | None = Field(None, ge=0, le=10**8)
    percent: float | None = Field(None, ge=-100, le=10000)
    units: int | None = Field(None, ge=0, le=10**9)
    answer: str | None = Field(None, max_length=1800)


def read_key():
    try:
        return KEY_FILE.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


async def choose(client: httpx.AsyncClient, message: Message):
    question = message.question
    if re.search(
        r"(?i)sk-[\w-]{12,}|bearer\s+\S+|(?:password|пароль|api[_ -]?key)\s*[:=]", question
    ):
        raise HTTPException(400, "Уберите секретные данные из сообщения.")
    key = read_key()
    if not key:
        raise HTTPException(503, "Не настроен ключ OpenAI.")
    response = await client.post(
        "https://api.openai.com/v1/responses",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": os.getenv("CHAT_MODEL", "gpt-4.1-mini"),
            "input": question,
            "instructions": RULES + f" Предыдущее действие: {message.previous}.",
            "tools": TOOLS,
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "store": False,
            "max_output_tokens": 600,
        },
    )
    if response.status_code == 429:
        raise HTTPException(503, "Лимит OpenAI исчерпан. Проверьте квоту или повторите позже.")
    if response.status_code in (401, 403):
        raise HTTPException(503, "OpenAI отклонил доступ. Проверьте ключ и разрешения.")
    response.raise_for_status()
    calls = [c for c in response.json()["output"] if c.get("type") == "function_call"]
    if len(calls) != 1 or calls[0]["name"] not in {t["name"] for t in TOOLS}:
        raise ValueError
    return calls[0]["name"], Arguments.model_validate(json.loads(calls[0]["arguments"]))


async def respond(client: httpx.AsyncClient, message: Message):
    name, args = await choose(client, message)
    if name == "explain":
        if not args.answer:
            raise ValueError
        return {"action": name, "answer": args.answer}
    price = message.inputs.price if message.price is None else message.price
    stock = message.stock
    if name == "price":
        if args.percent is not None and args.absolute is not None:
            raise ValueError
        if args.absolute is not None:
            price = args.absolute
        if args.percent is not None:
            price = price * (1 + args.percent / 100)
    if name == "stock" and args.units is not None:
        stock = args.units
    if price > 10**8:
        raise HTTPException(422, "Укажите меньшую цену.")
    task = Scenario(
        operation=name,
        inputs=message.inputs,
        price=money(price),
        stock=stock,
        target=message.target if args.target == "current" else args.target,
    )
    response = await client.post("http://worker:8000/scenario", json=task.model_dump())
    response.raise_for_status()
    data = response.json()
    return {
        "action": name,
        "answer": data["answer"],
        "rows": data.get("rows", []),
        "price": task.price,
        "stock": task.stock,
        "target": task.target,
    }
