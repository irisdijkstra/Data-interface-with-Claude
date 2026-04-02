"""ConversationService — per-user conversation history in Azure Table Storage.

Security invariants:
- PartitionKey is "{tenant_id}#{user_id}" — cross-user and cross-tenant access
  is structurally impossible because the PK is always constructed server-side.
- delete_conversation checks PK before issuing any delete.
- No raw user_id is logged — always hash it before logging.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from azure.data.tables.aio import TableServiceClient
from azure.identity.aio import DefaultAzureCredential

from app.models.chat import ChatResponse, ConversationMessage, MessageRole
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.config import Settings

logger = get_logger(__name__)

_TABLE_NAME = "Conversations"


def _make_partition_key(tenant_id: str, user_id: str) -> str:
    """Build the PartitionKey that scopes all queries to a single user+tenant."""
    return f"{tenant_id}#{user_id}"


def _make_row_key(conversation_id: str, timestamp: datetime) -> str:
    """Build a RowKey that sorts turns chronologically within a conversation."""
    ts_iso = timestamp.isoformat().replace(":", "-").replace("+", "Z")
    return f"{conversation_id}#{ts_iso}"


class ConversationService:
    """Store and retrieve conversation turns from Azure Table Storage."""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings
        self._credential = DefaultAzureCredential()
        storage_name = settings.AZURE_STORAGE_ACCOUNT_NAME
        self._endpoint = f"https://{storage_name}.table.core.windows.net"

    def _get_service_client(self) -> TableServiceClient:
        return TableServiceClient(
            endpoint=self._endpoint,
            credential=self._credential,
        )

    async def save_turn(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        user_message: str,
        assistant_response: ChatResponse,
    ) -> None:
        """Persist a single conversation turn (user + assistant messages)."""
        now = datetime.now(tz=timezone.utc)
        partition_key = _make_partition_key(tenant_id, user_id)
        row_key = _make_row_key(conversation_id, now)

        entity = {
            "PartitionKey": partition_key,
            "RowKey": row_key,
            "conversation_id": conversation_id,
            "tenant_id": tenant_id,
            # user_message stored for conversation continuity; access gated by PK
            "user_message": user_message,
            "assistant_answer": assistant_response.answer,
            "assistant_citations_json": json.dumps(
                [c.model_dump() for c in assistant_response.citations]
            ),
            "follow_up_questions_json": json.dumps(
                assistant_response.follow_up_questions
            ),
            "timestamp": now.isoformat(),
        }

        try:
            async with self._get_service_client() as service:
                table_client = service.get_table_client(_TABLE_NAME)
                await table_client.upsert_entity(entity)
            logger.debug(
                "conversation_turn_saved",
                tenant_id=tenant_id,
                conversation_id=conversation_id,
            )
        except Exception as exc:
            # Non-fatal: failing to save history should not break the response.
            logger.error(
                "conversation_save_failed",
                error=str(exc),
                exc_type=type(exc).__name__,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
            )

    async def get_history(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        max_turns: int = 5,
    ) -> list[ConversationMessage]:
        """Fetch the last *max_turns* turns for this user's conversation.

        The PartitionKey embeds both tenant_id and user_id — cross-user access
        is impossible without knowing both values.
        """
        partition_key = _make_partition_key(tenant_id, user_id)
        # Filter by partition key AND conversation_id prefix in RowKey
        query_filter = (
            f"PartitionKey eq '{partition_key}' "
            f"and RowKey ge '{conversation_id}#' "
            f"and RowKey lt '{conversation_id}$'"
        )

        messages: list[ConversationMessage] = []
        try:
            async with self._get_service_client() as service:
                table_client = service.get_table_client(_TABLE_NAME)
                entities = []
                async for entity in table_client.query_entities(
                    query_filter=query_filter,
                    select=["user_message", "assistant_answer", "timestamp"],
                ):
                    entities.append(entity)

            # Sort chronologically and take the last max_turns
            entities.sort(key=lambda e: e.get("timestamp", ""))
            recent = entities[-max_turns:]

            for entity in recent:
                ts_str = entity.get("timestamp", datetime.now(tz=timezone.utc).isoformat())
                try:
                    ts = datetime.fromisoformat(ts_str)
                except ValueError:
                    ts = datetime.now(tz=timezone.utc)

                messages.append(
                    ConversationMessage(
                        role=MessageRole.USER,
                        content=entity.get("user_message", ""),
                        timestamp=ts,
                    )
                )
                messages.append(
                    ConversationMessage(
                        role=MessageRole.ASSISTANT,
                        content=entity.get("assistant_answer", ""),
                        timestamp=ts,
                    )
                )

        except Exception as exc:
            logger.warning(
                "conversation_history_fetch_failed",
                error=str(exc),
                exc_type=type(exc).__name__,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
            )

        return messages

    async def list_conversations(
        self,
        tenant_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> list[dict]:
        """Return a paginated list of distinct conversations for this user.

        Each item: {conversation_id, last_message, timestamp}
        """
        partition_key = _make_partition_key(tenant_id, user_id)
        query_filter = f"PartitionKey eq '{partition_key}'"

        try:
            async with self._get_service_client() as service:
                table_client = service.get_table_client(_TABLE_NAME)
                entities = []
                async for entity in table_client.query_entities(
                    query_filter=query_filter,
                    select=["conversation_id", "assistant_answer", "timestamp"],
                ):
                    entities.append(entity)
        except Exception as exc:
            logger.error(
                "list_conversations_failed",
                error=str(exc),
                tenant_id=tenant_id,
            )
            return []

        # Group by conversation_id, pick the latest turn per conversation
        by_conv: dict[str, dict] = {}
        for entity in entities:
            conv_id = entity.get("conversation_id", "")
            ts = entity.get("timestamp", "")
            if conv_id not in by_conv or ts > by_conv[conv_id]["timestamp"]:
                by_conv[conv_id] = {
                    "conversation_id": conv_id,
                    "last_message": entity.get("assistant_answer", "")[:200],
                    "timestamp": ts,
                }

        # Sort by timestamp descending
        sorted_convs = sorted(
            by_conv.values(), key=lambda c: c["timestamp"], reverse=True
        )

        start = (page - 1) * page_size
        return sorted_convs[start : start + page_size]

    async def delete_conversation(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
    ) -> None:
        """Delete all turns for this conversation.

        Only rows whose PartitionKey matches this user+tenant are deleted.
        """
        partition_key = _make_partition_key(tenant_id, user_id)
        query_filter = (
            f"PartitionKey eq '{partition_key}' "
            f"and RowKey ge '{conversation_id}#' "
            f"and RowKey lt '{conversation_id}$'"
        )

        try:
            async with self._get_service_client() as service:
                table_client = service.get_table_client(_TABLE_NAME)
                to_delete = []
                async for entity in table_client.query_entities(
                    query_filter=query_filter,
                    select=["PartitionKey", "RowKey"],
                ):
                    # Double-check PK matches before adding to delete list
                    if entity.get("PartitionKey") == partition_key:
                        to_delete.append(
                            {"PartitionKey": entity["PartitionKey"], "RowKey": entity["RowKey"]}
                        )

                for item in to_delete:
                    await table_client.delete_entity(
                        partition_key=item["PartitionKey"],
                        row_key=item["RowKey"],
                    )

            logger.info(
                "conversation_deleted",
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                rows_deleted=len(to_delete),
            )
        except Exception as exc:
            logger.error(
                "conversation_delete_failed",
                error=str(exc),
                exc_type=type(exc).__name__,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
            )
            raise

    async def close(self) -> None:
        await self._credential.close()
