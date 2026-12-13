from dataclasses import dataclass
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import Settings

Count = Annotated[int, Field(ge=0)]
Price = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ForecastInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "sales_7": 12,
                    "sales_28": 56,
                    "previous_28": 61,
                    "sales_84": 183,
                    "active_days_28": 23,
                    "year_ago_28": 48,
                    "month": 5,
                    "event_days": 3,
                    "snap_days": 10,
                    "price": 2.5,
                    "previous_price": 2.45,
                }
            ]
        },
    )
    sales_7: Count
    sales_28: Count
    previous_28: Count
    sales_84: Count
    active_days_28: int = Field(ge=0, le=28)
    year_ago_28: Count
    month: int = Field(ge=1, le=12)
    event_days: int = Field(ge=0, le=28)
    snap_days: int = Field(ge=0, le=28)
    price: Price
    previous_price: Price

    @model_validator(mode="after")
    def check_totals(self) -> Self:
        if self.sales_7 > self.sales_28 or self.sales_28 + self.previous_28 > self.sales_84:
            raise ValueError("Inconsistent sales totals")
        if self.active_days_28 > self.sales_28 or bool(self.sales_28) != bool(self.active_days_28):
            raise ValueError("Inconsistent active days")
        return self


class ForecastOutput(BaseModel):
    predicted_sales: float = Field(ge=0, allow_inf_nan=False)
    forecast_days: int = 28
    model_name: str
    model_version: str
    run_id: str | None


@dataclass(frozen=True)
class Forecast:
    model: Any
    name: str
    version: str
    run_id: str | None

    def predict(self, payload: ForecastInput) -> ForecastOutput:
        import pandas as pd

        frame = pd.DataFrame([payload.model_dump()], dtype=float)
        value = self.model.predict(frame)[0]
        return ForecastOutput(
            predicted_sales=round(float(value), 2),
            model_name=self.name,
            model_version=self.version,
            run_id=self.run_id,
        )


def load_forecast(settings: Settings) -> Forecast:
    import mlflow

    mlflow.set_tracking_uri(settings.tracking_uri)
    client = mlflow.MlflowClient()
    current = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    model = mlflow.pyfunc.load_model(f"models:/{settings.model_name}/{current.version}")
    return Forecast(model, settings.model_name, str(current.version), current.run_id)
