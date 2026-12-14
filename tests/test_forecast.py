from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.config import Settings
from app.forecast import Forecast, ForecastInput, load_forecast

BODY = ForecastInput.model_config["json_schema_extra"]["examples"][0]


async def test_missing_model(client):
    assert (await client.post("/api/v1/tasks", json=BODY)).status_code == 503


@pytest.mark.parametrize(
    "changes",
    [
        {"price": -1},
        {"sales_28": 1},
        {"month": 13},
        {"active_days_28": 0},
        {"sales_84": 90},
        {"month": 0},
        {"target": 90},
    ],
)
async def test_bad_features(client, changes):
    assert (await client.post("/api/v1/tasks", json=BODY | changes)).status_code == 422


async def test_overload(app, client):
    app.state.publisher = AsyncMock()
    app.state.storage = AsyncMock()
    app.state.publisher.send.return_value = False
    response = await client.post("/api/v1/tasks", json=BODY)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    app.state.storage.pending.assert_not_awaited()


async def test_created(app, client):
    app.state.publisher = AsyncMock()
    app.state.storage = AsyncMock()
    app.state.publisher.send.return_value = True
    response = await client.post("/api/v1/tasks", json=BODY)
    assert response.status_code == 202
    task = app.state.publisher.send.await_args.args[0]
    app.state.storage.pending.assert_awaited_once_with(task)
    path = response.headers["location"]
    app.state.storage.read.return_value = None
    assert (await client.get(path)).status_code == 404
    app.state.storage.read.return_value = {"id": task.id, "status": "PENDING"}
    assert (await client.get(path)).json() == response.json()


def test_predict():
    model = Mock()
    model.predict.return_value = [34.5]
    forecast = Forecast(model, "m5", "1", "r1")
    assert forecast.predict(ForecastInput(**BODY)).predicted_sales == 34.5


def test_pinned_load(monkeypatch):
    import sys

    mlflow = Mock()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    client = mlflow.MlflowClient.return_value
    client.get_model_version_by_alias.return_value = SimpleNamespace(version="7", run_id="abc")
    loader = mlflow.pyfunc.load_model
    result = load_forecast(Settings(tracking_uri="http://localhost:5000", model_alias="test"))
    client.get_model_version_by_alias.assert_called_once_with("walmart-demand", "test")
    loader.assert_called_once_with("models:/walmart-demand/7")
    assert result.version == "7"
