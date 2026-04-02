from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.auth.azure_ad import TokenClaims
from app.dependencies import get_current_user, get_tenant_context
from app.models.chat import ConversationMessage
from app.models.tenant import TenantContext
from app.utils.logging import get_logger

router = APIRouter(prefix="/api/v1", tags=["History"])
logger = get_logger(__name__)


class ConversationSummary:
    def __init__(
        self,
        conversation_id: str,
        title: str,
        message_count: int,
        created_at: str,
        updated_at: str,
    ) -> None:
        self.conversation_id = conversation_id
        self.title = title
        self.message_count = message_count
        self.created_at = created_at
        self.updated_at = updated_at


@router.get(
    "/conversations",
    summary="List the current user's conversations",
)
async def list_conversations(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    tenant_context: TenantContext = Depends(get_tenant_context),
    current_user: TokenClaims = Depends(get_current_user),
) -> dict:
    """Return a paginated list of conversations belonging to the authenticated user.

    Scoping by (tenant_id, user_id) is enforced in the service layer.
    """
    from app.services.history_service import HistoryService  # noqa: PLC0415

    service = HistoryService(tenant_context=tenant_context)
    conversations, total = await service.list_conversations(
        user_id=current_user.user_id,
        page=page,
        page_size=page_size,
    )
    return {
        "items": conversations,
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get(
    "/conversations/{conversation_id}",
    summary="Get the full message history of a conversation",
)
async def get_conversation(
    conversation_id: str,
    tenant_context: TenantContext = Depends(get_tenant_context),
    current_user: TokenClaims = Depends(get_current_user),
) -> dict:
    """Return all messages for *conversation_id*.

    Raises 404 if the conversation does not exist or belongs to a different user.
    """
    from app.services.history_service import HistoryService  # noqa: PLC0415

    service = HistoryService(tenant_context=tenant_context)
    messages = await service.get_conversation(
        conversation_id=conversation_id,
        user_id=current_user.user_id,
    )
    if messages is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    return {"conversation_id": conversation_id, "messages": messages}


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
async def delete_conversation(
    conversation_id: str,
    tenant_context: TenantContext = Depends(get_tenant_context),
    current_user: TokenClaims = Depends(get_current_user),
) -> None:
    """Permanently delete a conversation owned by the authenticated user.

    Raises 404 if the conversation does not exist or belongs to a different user
    so that callers cannot enumerate foreign conversation IDs.
    """
    from app.services.history_service import HistoryService  # noqa: PLC0415

    service = HistoryService(tenant_context=tenant_context)
    deleted = await service.delete_conversation(
        conversation_id=conversation_id,
        user_id=current_user.user_id,
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
