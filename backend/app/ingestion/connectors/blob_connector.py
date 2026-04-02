"""BlobConnector — ingests files from Azure Blob Storage for a tenant.

Fetches the storage connection string from the tenant's Key Vault.
Supports: .pdf, .docx, .xlsx, .pptx, .txt, .csv, .html
Text extraction never logs file content.
"""

from __future__ import annotations

import io
import os
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from azure.identity.aio import DefaultAzureCredential
from azure.storage.blob.aio import BlobServiceClient

from app.utils import keyvault
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

_SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".csv", ".html"})
_STORAGE_SECRET_NAME = "blob-storage-connection-string"


class BlobConnector:
    """Lists and downloads files from Azure Blob Storage."""

    def __init__(self, tenant_context: "TenantContext") -> None:
        self._tenant_context = tenant_context
        self._connection_string: str | None = None

    async def _get_service_client(self) -> BlobServiceClient:
        if self._connection_string is None:
            self._connection_string = await keyvault.get_secret(
                self._tenant_context.key_vault_uri,
                _STORAGE_SECRET_NAME,
            )
        return BlobServiceClient.from_connection_string(self._connection_string)

    async def list_files(
        self,
    ) -> AsyncGenerator[tuple[str, str, bytes], None]:
        """Yield (container/path, filename, content_bytes) for all supported files.

        Only files with supported extensions are downloaded.
        """
        async with await self._get_service_client() as service:
            async for container in service.list_containers():
                container_name: str = container["name"]
                container_client = service.get_container_client(container_name)

                async for blob in container_client.list_blobs():
                    blob_name: str = blob.name
                    _, ext = os.path.splitext(blob_name.lower())
                    if ext not in _SUPPORTED_EXTENSIONS:
                        continue

                    relative_path = f"{container_name}/{blob_name}"
                    filename = os.path.basename(blob_name)

                    try:
                        blob_client = container_client.get_blob_client(blob_name)
                        stream = await blob_client.download_blob()
                        content: bytes = await stream.readall()
                        logger.debug(
                            "blob_downloaded",
                            tenant_id=self._tenant_context.tenant_id,
                            container=container_name,
                            blob=blob_name,
                            size_bytes=len(content),
                        )
                        yield relative_path, filename, content
                    except Exception as exc:
                        logger.warning(
                            "blob_download_failed",
                            container=container_name,
                            blob=blob_name,
                            error=str(exc),
                            tenant_id=self._tenant_context.tenant_id,
                        )

    def extract_text(self, filename: str, content: bytes) -> str:
        """Extract plain text from *content* based on the file extension of *filename*.

        Returns an empty string on any extraction error.
        File content is never logged.
        """
        _, ext = os.path.splitext(filename.lower())

        try:
            if ext == ".pdf":
                return self._extract_pdf(content)
            if ext == ".docx":
                return self._extract_docx(content)
            if ext == ".xlsx":
                return self._extract_xlsx(content)
            if ext == ".pptx":
                return self._extract_pptx(content)
            if ext in (".txt", ".csv"):
                return content.decode("utf-8", errors="replace")
            if ext == ".html":
                return self._extract_html(content)
        except Exception as exc:
            logger.warning(
                "text_extraction_failed",
                filename=filename,
                ext=ext,
                error=str(exc),
                exc_type=type(exc).__name__,
            )
        return ""

    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        import fitz  # PyMuPDF

        texts: list[str] = []
        with fitz.open(stream=content, filetype="pdf") as doc:
            for page in doc:
                texts.append(page.get_text())
        return "\n".join(texts)

    @staticmethod
    def _extract_docx(content: bytes) -> str:
        from docx import Document

        doc = Document(io.BytesIO(content))
        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())

    @staticmethod
    def _extract_xlsx(content: bytes) -> str:
        from openpyxl import load_workbook

        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        rows: list[str] = []
        for sheet in wb.worksheets:
            headers: list[str] = []
            first = True
            for row in sheet.iter_rows(values_only=True):
                if first:
                    headers = [str(cell) if cell is not None else "" for cell in row]
                    first = False
                    continue
                parts = [
                    f"{headers[i] if i < len(headers) else i}: {cell}"
                    for i, cell in enumerate(row)
                    if cell is not None
                ]
                if parts:
                    rows.append(", ".join(parts))
        wb.close()
        return "\n".join(rows)

    @staticmethod
    def _extract_pptx(content: bytes) -> str:
        from pptx import Presentation

        prs = Presentation(io.BytesIO(content))
        texts: list[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = "".join(run.text for run in para.runs).strip()
                        if text:
                            texts.append(text)
        return "\n".join(texts)

    @staticmethod
    def _extract_html(content: bytes) -> str:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(content, "html.parser")
        return soup.get_text(separator="\n", strip=True)

    @staticmethod
    def make_source_url(container_path: str) -> str:
        """Construct the canonical source URL for a blob."""
        return f"blob://{container_path}"
