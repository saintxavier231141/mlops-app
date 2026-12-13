from functools import lru_cache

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
