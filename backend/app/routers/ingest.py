import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from app.auth.azure_ad import TokenClaims
from app.dependencies import get_tenant_context, require_admin_role
from app.models.ingestion import IngestionJobRequest, IngestionResult
from app.models.tenant import TenantContext
from app.utils.logging import get_logger

router = APIRouter(prefix="/api/v1", tags=["Ingestion"])
logger = get_logger(__name__)

# In-process job status store — replace with Azure Table Storage or Redis in production
_jobs: dict[str, IngestionResult] = {}


async def _run_ingestion(
    job_id: str,
    request: IngestionJobRequest,
    tenant_context: TenantContext,
) -> None:
    """Background task that drives the ingestion pipeline."""
    from app.services.ingestion_service import IngestionService  # noqa: PLC0415

    service = IngestionService(tenant_context=tenant_context)
    try:
        result = await service.run(job_id=job_id, request=request)
    except Exception as exc:
        logger.exception("ingestion_job_failed", job_id=job_id, error=str(exc))
        existing = _jobs.get(job_id)
        result = IngestionResult(
            job_id=job_id,
            tenant_id=tenant_context.tenant_id,
            sources_processed=[],
            chunks_upserted=0,
            errors=[str(exc)],
            started_at=existing.started_at if existing else datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
    _jobs[job_id] = result


@router.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger an ingestion job for the authenticated tenant",
)
async def trigger_ingestion(
    body: IngestionJobRequest,
    background_tasks: BackgroundTasks,
    tenant_context: TenantContext = Depends(get_tenant_context),
    admin_user: TokenClaims = Depends(require_admin_role),
) -> JSONResponse:
    """Queue a background ingestion job and return a job_id immediately.

    Only users with the **DataBot.Admin** role may call this endpoint.
    The tenant_id is taken from the validated JWT — not from the request body.
    """
    job_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc)

    # Seed the status record so GET /ingest/{job_id} returns something immediately
    _jobs[job_id] = IngestionResult(
        job_id=job_id,
        tenant_id=tenant_context.tenant_id,
        sources_processed=[],
        chunks_upserted=0,
        errors=[],
        started_at=started_at,
        completed_at=None,
    )

    background_tasks.add_task(_run_ingestion, job_id, body, tenant_context)

    logger.info(
        "ingestion_job_queued",
        job_id=job_id,
        tenant_id=tenant_context.tenant_id,
        sources=[s.value for s in body.sources],
    )

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={"job_id": job_id, "status": "queued"},
    )


@router.get(
    "/ingest/{job_id}",
    response_model=IngestionResult,
    summary="Get the status of an ingestion job",
)
async def get_ingestion_job(
    job_id: str,
    tenant_context: TenantContext = Depends(get_tenant_context),
    admin_user: TokenClaims = Depends(require_admin_role),
) -> IngestionResult:
    """Return the current status of an ingestion job.

    Raises 404 if the job_id is unknown or belongs to a different tenant.
    """
    result = _jobs.get(job_id)
    if result is None or result.tenant_id != tenant_context.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job '{job_id}' not found",
        )
    return result
