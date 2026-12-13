import asyncio

from fastapi import APIRouter, HTTPException, Request, Response, status

from app.config import get_settings
from app.db import fetch_db_version
from app.forecast import ForecastInput, ForecastOutput
from app.health import check_all
from app.schemas import HealthResponse, LivenessResponse, VersionResponse
from app.version import get_app_version

service_router = APIRouter(tags=["service"])
api_router = APIRouter(prefix="/api/v1", tags=["api"])


@service_router.post("/process")
async def process(payload: ForecastInput, request: Request) -> ForecastOutput:
    forecast = getattr(request.app.state, "forecast", None)
    if forecast is None:
        raise HTTPException(503, "Model unavailable")
    return await asyncio.to_thread(forecast.predict, payload)


@service_router.get("/healthz", response_model=LivenessResponse)
async def healthz() -> LivenessResponse:
    return LivenessResponse()


@api_router.get("/version", response_model=VersionResponse)
async def version() -> VersionResponse:
    settings = get_settings()
    return VersionResponse(
        name=settings.app_name,
        version=get_app_version(),
        git_sha=settings.git_sha,
    )


@api_router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Какой-то компонент недоступен"}},
)
async def health(request: Request, response: Response) -> HealthResponse:
    engine = request.app.state.engine
    probes = {"postgres": lambda: fetch_db_version(engine)}
    components = await check_all(probes, timeout_s=get_settings().health_timeout_s)

    if all(c.status == "ok" for c in components):
        return HealthResponse(status="ok", components=components)
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="degraded", components=components)
