"""SharePointConnector — ingests files from a SharePoint site via Microsoft Graph.

Uses a service principal (not delegated user credentials) so it only accesses
the configured SharePoint site/drive, not personal OneDrive or mailboxes.
Credentials are fetched from the tenant's Key Vault.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from app.utils import keyvault
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

# Key Vault secret names for SharePoint service principal
_SP_TENANT_ID_SECRET = "sharepoint-sp-tenant-id"
_SP_CLIENT_ID_SECRET = "sharepoint-sp-client-id"
_SP_CLIENT_SECRET_SECRET = "sharepoint-sp-client-secret"
_SP_SITE_URL_SECRET = "sharepoint-site-url"

_SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".csv", ".html"})


class SharePointConnector:
    """List and download files from a SharePoint site using Microsoft Graph SDK."""

    def __init__(self, tenant_context: "TenantContext") -> None:
        self._tenant_context = tenant_context
        self._graph_client = None
        self._site_url: str | None = None

    async def _get_credentials(self) -> dict[str, str]:
        """Fetch all SharePoint credentials from Key Vault in parallel."""
        import asyncio

        sp_tenant_id, sp_client_id, sp_client_secret, site_url = await asyncio.gather(
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_TENANT_ID_SECRET),
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_CLIENT_ID_SECRET),
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_CLIENT_SECRET_SECRET),
            keyvault.get_secret(self._tenant_context.key_vault_uri, _SP_SITE_URL_SECRET),
        )
        return {
            "tenant_id": sp_tenant_id,
            "client_id": sp_client_id,
            "client_secret": sp_client_secret,
            "site_url": site_url,
        }

    async def _get_graph_client(self):
        """Return an authenticated Microsoft Graph ServiceClient."""
        if self._graph_client is not None:
            return self._graph_client

        from azure.identity.aio import ClientSecretCredential
        from msgraph import GraphServiceClient

        creds = await self._get_credentials()
        self._site_url = creds["site_url"]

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

    async def _get_site_id(self, client) -> str:
        """Resolve the SharePoint site URL to a Graph site id."""
        # site_url example: https://contoso.sharepoint.com/sites/MySite
        # Graph accepts: /sites/{hostname}:/{server_relative_path}
        from urllib.parse import urlparse

        parsed = urlparse(self._site_url)
        hostname = parsed.netloc
        path = parsed.path  # /sites/MySite

        sites = await client.sites.by_site_id(f"{hostname}:{path}").get()
        return sites.id

    async def list_files(
        self,
    ) -> AsyncGenerator[tuple[str, str, bytes], None]:
        """Yield (sharepoint_url, filename, content_bytes) for all supported files."""
        client = await self._get_graph_client()

        try:
            site_id = await self._get_site_id(client)
        except Exception as exc:
            logger.error(
                "sharepoint_site_id_resolution_failed",
                error=str(exc),
                tenant_id=self._tenant_context.tenant_id,
            )
            return

        try:
            drives = await client.sites.by_site_id(site_id).drives.get()
        except Exception as exc:
            logger.error(
                "sharepoint_drives_fetch_failed",
                error=str(exc),
                tenant_id=self._tenant_context.tenant_id,
            )
            return

        for drive in (drives.value or []):
            drive_id = drive.id
            async for sharepoint_url, filename, content in self._list_drive_items(
                client, site_id, drive_id, ""
            ):
                yield sharepoint_url, filename, content

    async def _list_drive_items(
        self,
        client,
        site_id: str,
        drive_id: str,
        folder_path: str,
    ) -> AsyncGenerator[tuple[str, str, bytes], None]:
        """Recursively list and download items from a drive folder."""
        try:
            if folder_path:
                items_response = await (
                    client.sites.by_site_id(site_id)
                    .drives.by_drive_id(drive_id)
                    .root.items_with_path(folder_path)
                    .children.get()
                )
            else:
                items_response = await (
                    client.sites.by_site_id(site_id)
                    .drives.by_drive_id(drive_id)
                    .root.children.get()
                )
        except Exception as exc:
            logger.warning(
                "sharepoint_folder_list_failed",
                folder=folder_path,
                error=str(exc),
                tenant_id=self._tenant_context.tenant_id,
            )
            return

        for item in items_response.value or []:
            if item.folder is not None:
                # Recurse into sub-folders
                sub_path = f"{folder_path}/{item.name}" if folder_path else item.name
                async for result in self._list_drive_items(
                    client, site_id, drive_id, sub_path
                ):
                    yield result
                continue

            filename: str = item.name or ""
            _, ext = os.path.splitext(filename.lower())
            if ext not in _SUPPORTED_EXTENSIONS:
                continue

            web_url: str = item.web_url or ""

            try:
                content_response = await (
                    client.sites.by_site_id(site_id)
                    .drives.by_drive_id(drive_id)
                    .items.by_drive_item_id(item.id)
                    .content.get()
                )
                if isinstance(content_response, bytes):
                    content = content_response
                else:
                    content = bytes(content_response)

                logger.debug(
                    "sharepoint_file_downloaded",
                    filename=filename,
                    size_bytes=len(content),
                    tenant_id=self._tenant_context.tenant_id,
                )
                yield web_url, filename, content
            except Exception as exc:
                logger.warning(
                    "sharepoint_file_download_failed",
                    filename=filename,
                    error=str(exc),
                    tenant_id=self._tenant_context.tenant_id,
                )

    def extract_text(self, filename: str, content: bytes) -> str:
        """Delegate to BlobConnector's extract_text for unified text extraction."""
        from app.ingestion.connectors.blob_connector import BlobConnector

        # Create a lightweight wrapper — BlobConnector.extract_text is a pure method
        connector = object.__new__(BlobConnector)
        return connector.extract_text(filename, content)
