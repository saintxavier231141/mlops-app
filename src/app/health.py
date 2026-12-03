import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from app.schemas import ComponentHealth

logger = logging.getLogger(__name__)


VersionProbe = Callable[[], Awaitable[str]]


async def check_component(name: str, probe: VersionProbe, timeout_s: float) -> ComponentHealth:
    started = time.perf_counter()
    try:
        version = await asyncio.wait_for(probe(), timeout=timeout_s)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        error = "timeout" if isinstance(exc, TimeoutError) else type(exc).__name__
        logger.warning(
            "health check failed",
            extra={"component": name, "error": error, "response_time_ms": elapsed_ms},
        )
        return ComponentHealth(name=name, status="error", response_time_ms=elapsed_ms, error=error)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return ComponentHealth(name=name, status="ok", version=version, response_time_ms=elapsed_ms)


async def check_all(probes: dict[str, VersionProbe], timeout_s: float) -> list[ComponentHealth]:

    return list(
        await asyncio.gather(
            *(check_component(name, probe, timeout_s) for name, probe in probes.items())
        )
    )
