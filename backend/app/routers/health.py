import httpx
from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.utils.logging import get_logger

router = APIRouter(tags=["Health"])
logger = get_logger(__name__)


@router.get("/health", include_in_schema=False)
async def health() -> JSONResponse:
    """Liveness probe — returns 200 as long as the process is running."""
    settings = get_settings()
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"status": "ok", "version": settings.VERSION},
    )


@router.get("/ready", include_in_schema=False)
async def ready() -> JSONResponse:
    """Readiness probe — checks upstream connectivity.

    Returns 200 only when both Azure OpenAI and AI Search are reachable via
    their private endpoints.  Returns 503 if either check fails.
    """
    settings = get_settings()
    failures: list[str] = []

    # Azure OpenAI — hit the deployments list endpoint (cheap, no tokens consumed)
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{settings.AZURE_OPENAI_ENDPOINT}/openai/deployments"
                "?api-version=2024-02-01",
                # Managed Identity auth is handled at call time; here we just
                # confirm the private endpoint is reachable (a 401 is fine)
            )
            if resp.status_code not in (200, 401, 403):
                failures.append(
                    f"azure_openai: unexpected status {resp.status_code}"
                )
    except Exception as exc:
        failures.append(f"azure_openai: {exc}")

    # Azure AI Search — hit the service-level stats endpoint
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{settings.AZURE_SEARCH_ENDPOINT}/servicestats"
                "?api-version=2023-11-01"
            )
            if resp.status_code not in (200, 401, 403):
                failures.append(
                    f"azure_search: unexpected status {resp.status_code}"
                )
    except Exception as exc:
        failures.append(f"azure_search: {exc}")

    if failures:
        logger.warning("readiness_check_failed", failures=failures)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "degraded", "failures": failures},
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"status": "ready"},
    )
