from types import SimpleNamespace
from unittest.mock import Mock

import mlflow
import pytest

from app import scenarios, worker
from app.config import Settings
from app.forecast import ForecastInput
from app.scenarios import Scenario, Scenarios

BODY = ForecastInput.model_config["json_schema_extra"]["examples"][0]


def model(version, base):
    return SimpleNamespace(
        name="m",
        version=version,
        run_id=version,
        predict=lambda x: SimpleNamespace(predicted_sales=base - x.price),
    )


@pytest.fixture
def service(monkeypatch):
    def lookup(name, version):
        return SimpleNamespace(tags={"algorithm": "cat-full" if version == "3" else "lightgbm"})

    def run(version):
        metrics = {"cv_wape": 28.3}
        if version == "4":
            metrics["test_wape"] = 25.563
        return SimpleNamespace(data=SimpleNamespace(metrics=metrics))

    client = SimpleNamespace(get_run=run, get_model_version=lookup)
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kw: client)
    monkeypatch.setattr(scenarios, "load_forecast", Mock(return_value=model("3", 25)))
    return Scenarios(Settings(), model("4", 23))


def task(name, **kw):
    return Scenario(operation=name, inputs=BODY, price=3.5, **kw)


async def test_compare_and_score(service):
    compare = await service.calculate(task("compare"))
    assert [r["version"] for r in compare["rows"]] == ["4", "3"]
    assert [r["units"] for r in compare["rows"]] == [19.5, 21.5]
    assert [r["price"] for r in compare["rows"]] == [3.5, 3.5]
    scores = await service.calculate(task("quality"))
    assert "25.56%" in scores["answer"]
    assert scores["rows"][1]["test_wape"] is None
    assert scenarios.load_forecast.call_count == 1
    assert "0.00" not in scores["answer"]


async def test_stock_and_price(service):
    assert "Сколько" in service.run(task("stock"))["answer"]
    assert "Не хватает 1" in service.run(task("stock", stock=19))["answer"]
    assert "хватит" in service.run(task("stock", stock=20))["answer"]
    price = service.run(task("price"))
    assert price["rows"][0]["price"] == 2.5
    assert price["rows"][1]["revenue"] == 68.25
    assert service.run(task("forecast", target="challenger"))["rows"][0]["version"] == "3"
    assert service.run(task("forecast", target="CatBoost"))["rows"][0]["units"] == 21.5
    assert service.run(task("forecast", target="LightGBM"))["rows"][0]["units"] == 19.5


async def test_worker_endpoint(service, monkeypatch):
    from asyncio import Semaphore

    monkeypatch.setattr(worker.app.state, "scenarios", service, raising=False)
    monkeypatch.setattr(
        worker.app.state, "worker", SimpleNamespace(slots=Semaphore(1)), raising=False
    )
    assert (await worker.scenario(task("forecast")))["rows"][0]["units"] == 19.5
    service.alternative = service.primary
    assert "версию" in service.run(task("compare"))["answer"]
