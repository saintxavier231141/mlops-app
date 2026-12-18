from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_", extra="ignore")
    app_name: str = "mlops-app"
    log_level: str = "INFO"
    database_url: str = "postgresql+asyncpg://localhost:5432/app"
    health_timeout_s: float = 2.0
    git_sha: str = "unknown"
    tracking_uri: str | None = None
    model_name: str = "walmart-demand"
    model_alias: str = "champion"
    rabbit_url: str | None = None
    queue: str = "forecasts"
    queue_limit: int = Field(default=30, ge=0)
    concurrency: int = Field(default=2, gt=0, le=32)
    prefetch: int | None = Field(default=None, ge=0)
    inference_ms: int = Field(default=250, ge=0, le=30000)
    attempts: int = Field(default=3, ge=1, le=10)
    publish_timeout: float = Field(default=1, gt=0)
    worker_host: str = "127.0.0.1"
    worker_port: int = Field(default=8000, ge=1, le=65535)

    @property
    def slots(self):
        return self.concurrency if self.prefetch is None else self.prefetch


@lru_cache
def get_settings() -> Settings:
    return Settings()
