"""IndexWriter — upserts ChunkDocuments into Azure AI Search with dedup tracking.

Tracks ingestion state in Azure Table Storage so unchanged files are skipped.
Embeddings are batched via EmbeddingService.embed_batch.
Azure AI Search upserts are batched at 1000 per call (SDK batch limit).
All operations are idempotent (MergeOrUpload action).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from azure.data.tables.aio import TableServiceClient
from azure.identity.aio import DefaultAzureCredential
from azure.search.documents.aio import SearchClient
from azure.search.documents.models import IndexDocumentsBatch

from app.models.ingestion import ChunkDocument
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.config import Settings
    from app.services.embedding import EmbeddingService

logger = get_logger(__name__)

_SEARCH_BATCH_SIZE = 1000
_STATE_TABLE_NAME = "IngestionState"


class IndexWriter:
    """Embeds and upserts chunks into Azure AI Search; tracks state in Table Storage."""

    def __init__(
        self,
        settings: "Settings",
        embedding_service: "EmbeddingService",
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._credential = DefaultAzureCredential()
        storage_name = settings.AZURE_STORAGE_ACCOUNT_NAME
        self._table_endpoint = f"https://{storage_name}.table.core.windows.net"

    def _get_search_client(self, index_name: str) -> SearchClient:
        return SearchClient(
            endpoint=self._settings.AZURE_SEARCH_ENDPOINT,
            index_name=index_name,
            credential=self._credential,
        )

    def _get_table_service(self) -> TableServiceClient:
        return TableServiceClient(
            endpoint=self._table_endpoint,
            credential=self._credential,
        )

    async def upsert_chunks(
        self, chunks: list[ChunkDocument], tenant_id: str, index_name: str
    ) -> int:
        """Embed all chunks and upsert them into the search index.

        Args:
            chunks: List of ChunkDocument objects (content_vector may be None).
            tenant_id: Tenant identifier — used for logging only.
            index_name: Azure AI Search index to upsert into.

        Returns:
            Number of chunks successfully upserted.
        """
        if not chunks:
            return 0

        # Embed all content in batches of 16
        texts = [chunk.content for chunk in chunks]
        vectors = await self._embedding_service.embed_batch(texts)

        for chunk, vector in zip(chunks, vectors):
            chunk.content_vector = vector

        # Build Azure Search documents
        search_docs = [self._chunk_to_search_doc(chunk) for chunk in chunks]

        total_upserted = 0
        async with self._get_search_client(index_name) as client:
            for batch_start in range(0, len(search_docs), _SEARCH_BATCH_SIZE):
                batch = search_docs[batch_start : batch_start + _SEARCH_BATCH_SIZE]
                try:
                    results = await client.upload_documents(documents=batch)
                    succeeded = sum(1 for r in results if r.succeeded)
                    total_upserted += succeeded
                    logger.debug(
                        "search_upsert_batch_complete",
                        tenant_id=tenant_id,
                        batch_start=batch_start,
                        batch_size=len(batch),
                        succeeded=succeeded,
                    )
                except Exception as exc:
                    logger.error(
                        "search_upsert_batch_failed",
                        tenant_id=tenant_id,
                        batch_start=batch_start,
                        error=str(exc),
                        exc_type=type(exc).__name__,
                    )

        logger.info(
            "index_writer_upsert_complete",
            tenant_id=tenant_id,
            total_chunks=len(chunks),
            upserted=total_upserted,
        )
        return total_upserted

    @staticmethod
    def _chunk_to_search_doc(chunk: ChunkDocument) -> dict:
        """Convert a ChunkDocument to a flat dict for Azure AI Search."""
        return {
            "id": chunk.id,
            "tenant_id": chunk.tenant_id,
            "content": chunk.content,
            "content_vector": chunk.content_vector,
            "source_type": chunk.source_type,
            "source_url": chunk.source_url,
            "doc_title": chunk.doc_title,
            "page_num": chunk.page_num,
            "ingested_at": chunk.ingested_at.isoformat(),
            "metadata_json": chunk.metadata_json,
        }

    # ------------------------------------------------------------------
    # Ingestion state tracking
    # ------------------------------------------------------------------

    def _state_partition_key(self, tenant_id: str) -> str:
        return f"ingestion#{tenant_id}"

    def _state_row_key(self, source_url: str) -> str:
        import hashlib

        return hashlib.sha256(source_url.encode()).hexdigest()[:40]

    async def should_reingest(
        self, source_url: str, tenant_id: str, content_hash: str
    ) -> bool:
        """Return True if the content hash has changed (or no record exists).

        Returns False if the stored hash matches — meaning we can skip this file.
        """
        partition_key = self._state_partition_key(tenant_id)
        row_key = self._state_row_key(source_url)

        try:
            async with self._get_table_service() as service:
                table_client = service.get_table_client(_STATE_TABLE_NAME)
                entity = await table_client.get_entity(
                    partition_key=partition_key, row_key=row_key
                )
            stored_hash = entity.get("content_hash", "")
            return stored_hash != content_hash
        except Exception:
            # Entity doesn't exist or any other error → reingest
            return True

    async def mark_ingested(
        self,
        source_url: str,
        tenant_id: str,
        content_hash: str,
        chunk_count: int,
    ) -> None:
        """Record that this source_url was ingested with the given content hash."""
        partition_key = self._state_partition_key(tenant_id)
        row_key = self._state_row_key(source_url)
        now = datetime.now(tz=timezone.utc).isoformat()

        entity = {
            "PartitionKey": partition_key,
            "RowKey": row_key,
            "source_url": source_url,
            "tenant_id": tenant_id,
            "content_hash": content_hash,
            "chunk_count": chunk_count,
            "ingested_at": now,
        }

        try:
            async with self._get_table_service() as service:
                table_client = service.get_table_client(_STATE_TABLE_NAME)
                await table_client.upsert_entity(entity)
            logger.debug(
                "ingestion_state_recorded",
                source_url=source_url,
                tenant_id=tenant_id,
                chunk_count=chunk_count,
            )
        except Exception as exc:
            logger.warning(
                "ingestion_state_record_failed",
                source_url=source_url,
                error=str(exc),
                tenant_id=tenant_id,
            )

    async def close(self) -> None:
        await self._credential.close()
