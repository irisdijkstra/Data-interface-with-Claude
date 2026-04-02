import asyncio
import json
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.auth.azure_ad import TokenClaims
from app.config import get_settings
from app.dependencies import get_current_user, get_tenant_context
from app.models.chat import ChatRequest, StreamEvent
from app.models.tenant import TenantContext
from app.utils.logging import bind_request_context, get_logger

router = APIRouter(prefix="/api/v1", tags=["Chat"])
logger = get_logger(__name__)

settings = get_settings()
limiter = Limiter(key_func=get_remote_address)


def _user_key(request: Request) -> str:
    """Rate-limit key: prefer authenticated user_id over IP address."""
    user: TokenClaims | None = getattr(request.state, "user", None)
    if user is not None:
        return f"user:{user.user_id}"
    return get_remote_address(request)


async def _sse_stream(
    request: ChatRequest,
    tenant_context: TenantContext,
    user_id: str,
) -> AsyncGenerator[str, None]:
    """Drive the RAG pipeline and yield Server-Sent Events.

    Each event is formatted as:

        event: <type>\\n
        data: <payload>\\n\\n
    """
    # Import here to avoid circular imports at module load time
    from app.services.rag_pipeline import RagPipeline  # noqa: PLC0415

    pipeline = RagPipeline(tenant_context=tenant_context)
    try:
        async for event in pipeline.process_query(
            request=request, user_id=user_id
        ):
            yield f"event: {event.event}\ndata: {event.data}\n\n"
    except Exception as exc:
        logger.exception("rag_pipeline_error", error=str(exc))
        error_event = StreamEvent(event="error", data=json.dumps({"detail": "Internal processing error"}))
        yield f"event: {error_event.event}\ndata: {error_event.data}\n\n"


@router.post(
    "/chat",
    summary="Stream a RAG-powered answer",
    response_description="Server-Sent Events stream",
)
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute", key_func=_user_key)
async def chat(
    http_request: Request,
    body: ChatRequest,
    tenant_context: TenantContext = Depends(get_tenant_context),
    current_user: TokenClaims = Depends(get_current_user),
) -> StreamingResponse:
    """Accept a user question and stream the answer as SSE.

    - **event: token** — incremental text from the LLM
    - **event: structured** — final JSON payload (ChatResponse serialised)
    - **event: error** — error detail; client should surface this to the user
    """
    trace_id = str(uuid.uuid4())
    bind_request_context(
        tenant_id=tenant_context.tenant_id,
        user_id=current_user.user_id,
        trace_id=trace_id,
    )

    return StreamingResponse(
        _sse_stream(body, tenant_context, current_user.user_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable Nginx buffering
            "X-Trace-Id": trace_id,
        },
    )
