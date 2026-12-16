import math
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response, status

from app.config import get_settings
from app.db import fetch_db_version
from app.forecast import ForecastInput
from app.health import check_all
from app.schemas import HealthResponse, LivenessResponse, VersionResponse
from app.tasks import Status, Task
from app.version import get_app_version

service_router = APIRouter(tags=["service"])
api_router = APIRouter(prefix="/api/v1", tags=["api"])


@api_router.post("/tasks", status_code=202)
async def submit(payload: ForecastInput, request: Request, response: Response) -> Status:
    publisher = getattr(request.app.state, "publisher", None)
    task = Task(id=request.state.task_id, inputs=payload)
    if publisher is None or not await publisher.send(task):
        delay = max(1, math.ceil(get_settings().inference_ms / 1000))
        raise HTTPException(503, "Queue unavailable", headers={"Retry-After": str(delay)})
    await request.app.state.storage.pending(task)
    response.headers["Location"] = f"/api/v1/tasks/{task.id}"
    return Status(id=task.id, status="PENDING")


@api_router.get("/tasks/{task_id}")
async def task_status(task_id: UUID, request: Request) -> Status:
    row = await request.app.state.storage.read(task_id)
    if not row:
        raise HTTPException(404, "Unknown task")
    return Status.model_validate(row)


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
