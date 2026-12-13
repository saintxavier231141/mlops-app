from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import main
from app.config import Settings
from app.forecast import Forecast, ForecastInput, load_forecast

BODY = ForecastInput.model_config["json_schema_extra"]["examples"][0]


async def test_missing_model(client):
    assert (await client.post("/process", json=BODY)).status_code == 503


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
    assert (await client.post("/process", json=BODY | changes)).status_code == 422


async def test_startup_once_per_version(app, client, monkeypatch):
    settings = Settings(tracking_uri="http://localhost:5000")
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    model = Mock()
    model.predict.return_value = [34.5]
    loader = Mock(side_effect=[Forecast(model, "m5", "1", "r1"), Forecast(model, "m5", "2", "r2")])
    monkeypatch.setattr(main, "load_forecast", loader)
    for version in ("1", "2"):
        async with app.router.lifespan_context(app):
            for _ in range(2):
                response = await client.post("/process", json=BODY)
                assert response.json() == {
                    "predicted_sales": 34.5,
                    "forecast_days": 28,
                    "model_name": "m5",
                    "model_version": version,
                    "run_id": "r" + version,
                }
            assert loader.call_count == int(version)
    assert model.predict.call_count == 4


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
