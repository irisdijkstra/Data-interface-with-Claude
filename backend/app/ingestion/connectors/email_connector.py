"""EmailConnector — ingests attachments from a shared mailbox via Microsoft Graph.

Privacy constraints:
- Only processes attachments — email body text is NEVER ingested.
- Only shared mailboxes are accessed, not personal user mailboxes.
- Filtered to the last 90 days with attachments.
- source_url encodes message_id and attachment name only (no body content).
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from app.utils import keyvault
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

_MAILBOX_ADDRESS_SECRET = "shared-mailbox-address"
_SP_TENANT_ID_SECRET = "email-sp-tenant-id"
_SP_CLIENT_ID_SECRET = "email-sp-client-id"
_SP_CLIENT_SECRET_SECRET = "email-sp-client-secret"

_DAYS_LOOKBACK = 90
_SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".csv", ".html"})


class EmailConnector:
    """Access attachments from a shared mailbox via Microsoft Graph API."""

    def __init__(self, tenant_context: "TenantContext") -> None:
        self._tenant_context = tenant_context
        self._graph_client = None
        self._mailbox_address: str | None = None

    async def _get_credentials(self) -> dict[str, str]:
        import asyncio

        sp_tenant_id, sp_client_id, sp_client_secret, mailbox = await asyncio.gather(
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_TENANT_ID_SECRET),
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_CLIENT_ID_SECRET),
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_CLIENT_SECRET_SECRET),
            keyvault.get_secret(self._tenant_context.key_vault_uri, _MAILBOX_ADDRESS_SECRET),
        )
        return {
            "tenant_id": sp_tenant_id,
            "client_id": sp_client_id,
            "client_secret": sp_client_secret,
            "mailbox_address": mailbox,
        }

    async def _get_graph_client(self):
        if self._graph_client is not None:
            return self._graph_client

        from azure.identity.aio import ClientSecretCredential
        from msgraph import GraphServiceClient

        creds = await self._get_credentials()
        self._mailbox_address = creds["mailbox_address"]

        credential = ClientSecretCredential(
            tenant_id=creds["tenant_id"],
            client_id=creds["client_id"],
            client_secret=creds["client_secret"],
        )
        scopes = ["https://graph.microsoft.com/.default"]
        self._graph_client = GraphServiceClient(
            credentials=credential,
            scopes=scopes,
        )
        return self._graph_client

    async def list_attachments(
        self,
    ) -> AsyncGenerator[tuple[str, str, bytes], None]:
        """Yield (label, filename, content_bytes) for supported attachments.

        label — "{email_subject} / {attachment_name}" used for doc_title
        source_url — "email://{message_id}/{attachment_name}"

        Only emails from the last 90 days that have attachments are processed.
        Email body is never read.
        """
        client = await self._get_graph_client()
        mailbox = self._mailbox_address

        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=_DAYS_LOOKBACK)
        cutoff_str = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Build OData filter: received in last 90 days AND has attachments
        odata_filter = f"receivedDateTime ge {cutoff_str} and hasAttachments eq true"

        logger.info(
            "email_listing_start",
            mailbox=mailbox,
            tenant_id=self._tenant_context.tenant_id,
            cutoff=cutoff_str,
        )

        try:
            messages_page = await (
                client.users.by_user_id(mailbox)
                .messages.get(
                    request_configuration=self._build_message_request_config(odata_filter)
                )
            )
        except Exception as exc:
            logger.error(
                "email_messages_fetch_failed",
                error=str(exc),
                exc_type=type(exc).__name__,
                mailbox=mailbox,
                tenant_id=self._tenant_context.tenant_id,
            )
            return

        while messages_page is not None:
            for message in messages_page.value or []:
                message_id = message.id or ""
                subject = (message.subject or "no-subject").strip()

                async for label, filename, content in self._process_message_attachments(
                    client, mailbox, message_id, subject
                ):
                    yield label, filename, content

            # Follow @odata.nextLink pagination
            if messages_page.odata_next_link:
                try:
                    from msgraph.generated.users.item.messages.messages_request_builder import (
                        MessagesRequestBuilder,
                    )
                    messages_page = await client.users.by_user_id(mailbox).messages.with_url(
                        messages_page.odata_next_link
                    ).get()
                except Exception as exc:
                    logger.warning("email_pagination_failed", error=str(exc))
                    break
            else:
                break

    async def _process_message_attachments(
        self,
        client,
        mailbox: str,
        message_id: str,
        subject: str,
    ) -> AsyncGenerator[tuple[str, str, bytes], None]:
        """Yield attachments for a single email message."""
        try:
            attachments_response = await (
                client.users.by_user_id(mailbox)
                .messages.by_message_id(message_id)
                .attachments.get()
            )
        except Exception as exc:
            logger.warning(
                "email_attachment_list_failed",
                message_id=message_id,
                error=str(exc),
                tenant_id=self._tenant_context.tenant_id,
            )
            return

        for attachment in attachments_response.value or []:
            att_name: str = getattr(attachment, "name", "") or ""
            _, ext = os.path.splitext(att_name.lower())
            if ext not in _SUPPORTED_EXTENSIONS:
                continue

            content_bytes = getattr(attachment, "content_bytes", None)
            if content_bytes is None:
                continue

            if isinstance(content_bytes, str):
                import base64
                try:
                    raw_bytes = base64.b64decode(content_bytes)
                except Exception:
                    continue
            elif isinstance(content_bytes, (bytes, bytearray)):
                raw_bytes = bytes(content_bytes)
            else:
                continue

            label = f"{subject} / {att_name}"
            logger.debug(
                "email_attachment_processed",
                filename=att_name,
                size_bytes=len(raw_bytes),
                tenant_id=self._tenant_context.tenant_id,
            )
            yield label, att_name, raw_bytes

    @staticmethod
    def make_source_url(message_id: str, attachment_name: str) -> str:
        return f"email://{message_id}/{attachment_name}"

    @staticmethod
    def _build_message_request_config(odata_filter: str):
        """Build the request configuration for listing messages."""
        from msgraph.generated.users.item.messages.messages_request_builder import (
            MessagesRequestBuilder,
        )

        query_params = MessagesRequestBuilder.MessagesRequestBuilderGetQueryParameters(
            filter=odata_filter,
            select=["id", "subject", "hasAttachments", "receivedDateTime"],
            top=50,
        )
        from msgraph.generated.users.item.messages.messages_request_builder import (
            MessagesRequestBuilder,
        )
        from kiota_abstractions.base_request_configuration import RequestConfiguration

        return RequestConfiguration(query_parameters=query_params)

    def extract_text(self, filename: str, content: bytes) -> str:
        """Delegate text extraction to BlobConnector."""
        from app.ingestion.connectors.blob_connector import BlobConnector

        connector = object.__new__(BlobConnector)
        return connector.extract_text(filename, content)
