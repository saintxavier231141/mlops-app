import asyncio
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.forecast import Forecast, ForecastInput, load_forecast


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inputs: ForecastInput
    operation: Literal["forecast", "price", "compare", "stock", "quality"]
    target: Literal["champion", "challenger", "LightGBM", "CatBoost"] = "champion"
    stock: int | None = Field(default=None, ge=0, le=10**9)
    price: float = Field(ge=0, le=10**8, allow_inf_nan=False)


def money(value):
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def describe(client, forecast):
    version = client.get_model_version(forecast.name, forecast.version)
    tag = version.tags.get("algorithm", "")
    name = next(
        (
            v
            for k, v in (
                ("cat", "CatBoost"),
                ("lightgbm", "LightGBM"),
                ("random-forest", "Random Forest"),
            )
            if tag.startswith(k)
        ),
        forecast.name,
    )
    metrics = client.get_run(forecast.run_id).data.metrics if forecast.run_id else {}
    return {
        "model": name,
        "version": forecast.version,
        "run_id": forecast.run_id,
        "cv_wape": metrics.get("cv_wape"),
        "test_wape": metrics.get("test_wape"),
    }


def predict(model, inputs, price, info):
    result = model.predict(inputs.model_copy(update={"price": price}))
    return {
        **info,
        "price": price,
        "units": result.predicted_sales,
        "revenue": money(result.predicted_sales * price),
    }


class Scenarios:
    def __init__(self, settings: Settings, primary: Forecast):
        self.settings = settings
        self.primary = primary
        self.alternative = None
        self.lock = asyncio.Lock()

    async def calculate(self, item: Scenario):
        async with self.lock:
            return await asyncio.to_thread(self.run, item)

    def run(self, item):
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=self.settings.tracking_uri)
        primary = self.primary
        info = describe(client, primary)
        models = [(primary, info)]
        if item.operation in ("compare", "quality") or item.target not in (
            self.settings.model_alias,
            info["model"],
        ):
            alias = "challenger" if self.settings.model_alias == "champion" else "champion"
            if self.alternative is None:
                self.alternative = load_forecast(
                    self.settings.model_copy(update={"model_alias": alias})
                )
            other = self.alternative
            if other.version == primary.version:
                return {
                    "answer": "Обе роли указывают на одну версию. Проверьте псевдонимы в MLflow."
                }
            models.append((other, describe(client, other)))
        if item.operation == "quality":
            return quality([v for _, v in models])
        if item.operation == "compare":
            rows = [predict(m, item.inputs, item.price, v) for m, v in models]
            diff = abs(rows[0]["units"] - rows[1]["units"])
            return {
                "answer": f"Прогнозы на 28 дней отличаются на {diff:.2f} шт. "
                "Обе модели получили одни и те же данные.",
                "rows": rows,
            }
        if item.target in ("champion", "challenger") and item.target != self.settings.model_alias:
            primary, info = models[-1]
        elif item.target not in ("champion", "challenger"):
            match = next((pair for pair in models if pair[1]["model"] == item.target), None)
            if match is None:
                return {"answer": "Выбранной модели нет среди двух доступных версий."}
            primary, info = match
        row = predict(primary, item.inputs, item.price, info)
        units = row["units"]
        answer = f"Прогноз на 28 дней — {units:.2f} шт. при цене {item.price:.2f}."
        rows = [row]
        if item.operation == "price":
            base = predict(primary, item.inputs, item.inputs.price, info)
            rows.insert(0, base)
            answer = (
                f"При цене {item.price:.2f} прогноз составит {units:.2f} шт. за 28 дней. "
                f"Изменение к исходной цене {item.inputs.price:.2f} по объёму "
                f"{units - base['units']:+.2f} шт., по выручке "
                f"{row['revenue'] - base['revenue']:+.2f}. "
                "Это сценарная оценка. Она не доказывает влияние цены на спрос."
            )
        elif item.operation == "stock":
            if item.stock is None:
                return {"answer": "Сколько единиц товара сейчас в наличии?"}
            gap = item.stock - math.ceil(units)
            answer += (
                f" В наличии {item.stock} шт. "
                + (f"Не хватает {-gap} шт." if gap < 0 else f"Запаса хватит, останется {gap} шт.")
                + " Спрос округлён вверх, без учёта новых поставок."
            )
        else:
            answer += f" Ожидаемая выручка — {row['revenue']:.2f}."
        return {"answer": answer, "rows": rows}


def quality(rows):
    parts = []
    for row in rows:
        scores = [
            f"{label} {row[key]:.2f}%"
            for key, label in (("cv_wape", "на валидации"), ("test_wape", "на тесте"))
            if row[key] is not None
        ]
        parts.append(
            f"{row['model']} v{row['version']} — "
            + (", ".join(scores) or "нет сопоставимых метрик")
            + "."
        )
    return {
        "answer": " ".join(parts) + " WAPE показывает долю суммарной абсолютной "
        "ошибки в фактических продажах. Чем меньше, тем лучше. Это оценка по выборке, "
        "у отдельного товара ошибка может отличаться.",
        "rows": rows,
    }
