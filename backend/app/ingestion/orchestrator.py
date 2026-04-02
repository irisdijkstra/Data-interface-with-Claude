"""IngestionOrchestrator — coordinates all connectors → chunker → index writer.

Per-file errors are collected without aborting the job.
Unchanged files (same content hash) are skipped via IndexWriter.should_reingest.
Logs progress with structlog; never logs file content.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.models.ingestion import IngestionJobRequest, IngestionResult, IngestionSource
from app.services.embedding import EmbeddingService
from app.ingestion.chunker import Chunker
from app.ingestion.index_writer import IndexWriter
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.config import Settings
    from app.models.tenant import TenantContext

logger = get_logger(__name__)


def _content_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class IngestionOrchestrator:
    """Runs a full ingestion job for all requested sources."""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings

    async def run(
        self,
        request: IngestionJobRequest,
        tenant_context: "TenantContext",
    ) -> IngestionResult:
        """Execute the ingestion job and return a result summary.

        For each requested source:
        1. Instantiate the connector.
        2. Iterate files/schemas.
        3. Check content hash — skip if unchanged (unless force_reingest=True).
        4. Extract text, chunk, embed, upsert.
        5. Collect per-file errors without aborting.
        """
        job_id = str(uuid.uuid4())
        tenant_id = tenant_context.tenant_id
        started_at = datetime.now(tz=timezone.utc)

        logger.info(
            "ingestion_job_start",
            job_id=job_id,
            tenant_id=tenant_id,
            sources=[s.value for s in request.sources],
            force_reingest=request.force_reingest,
        )

        embedding_service = EmbeddingService(self._settings)
        index_writer = IndexWriter(self._settings, embedding_service)
        chunker = Chunker()

        total_upserted = 0
        errors: list[str] = []
        sources_processed: list[IngestionSource] = []

        for source in request.sources:
            source_upserted, source_errors = await self._run_source(
                source=source,
                tenant_context=tenant_context,
                request=request,
                chunker=chunker,
                index_writer=index_writer,
                job_id=job_id,
            )
            total_upserted += source_upserted
            errors.extend(source_errors)
            if source not in sources_processed:
                sources_processed.append(source)

        await embedding_service.close()
        await index_writer.close()

        completed_at = datetime.now(tz=timezone.utc)
        logger.info(
            "ingestion_job_complete",
            job_id=job_id,
            tenant_id=tenant_id,
            total_upserted=total_upserted,
            error_count=len(errors),
            duration_seconds=(completed_at - started_at).total_seconds(),
        )

        return IngestionResult(
            job_id=job_id,
            tenant_id=tenant_id,
            sources_processed=sources_processed,
            chunks_upserted=total_upserted,
            errors=errors,
            started_at=started_at,
            completed_at=completed_at,
        )

    async def _run_source(
        self,
        source: IngestionSource,
        tenant_context: "TenantContext",
        request: IngestionJobRequest,
        chunker: Chunker,
        index_writer: IndexWriter,
        job_id: str,
    ) -> tuple[int, list[str]]:
        """Process a single IngestionSource; returns (upserted_count, errors)."""
        tenant_id = tenant_context.tenant_id
        upserted = 0
        errors: list[str] = []

        logger.info(
            "ingestion_source_start",
            source=source.value,
            tenant_id=tenant_id,
            job_id=job_id,
        )

        try:
            if source == IngestionSource.BLOB:
                upserted, errors = await self._ingest_blob(
                    tenant_context, request, chunker, index_writer
                )
            elif source == IngestionSource.SQL:
                upserted, errors = await self._ingest_sql(
                    tenant_context, request, chunker, index_writer
                )
            elif source == IngestionSource.SHAREPOINT:
                upserted, errors = await self._ingest_sharepoint(
                    tenant_context, request, chunker, index_writer
                )
            elif source == IngestionSource.EMAIL:
                upserted, errors = await self._ingest_email(
                    tenant_context, request, chunker, index_writer
                )
        except Exception as exc:
            msg = f"Source {source.value} failed: {type(exc).__name__}: {exc}"
            logger.error(
                "ingestion_source_failed",
                source=source.value,
                tenant_id=tenant_id,
                error=str(exc),
                exc_type=type(exc).__name__,
            )
            errors.append(msg)

        logger.info(
            "ingestion_source_complete",
            source=source.value,
            tenant_id=tenant_id,
            upserted=upserted,
            errors=len(errors),
            job_id=job_id,
        )
        return upserted, errors

    async def _ingest_blob(
        self,
        tenant_context: "TenantContext",
        request: IngestionJobRequest,
        chunker: Chunker,
        index_writer: IndexWriter,
    ) -> tuple[int, list[str]]:
        from app.ingestion.connectors.blob_connector import BlobConnector

        connector = BlobConnector(tenant_context)
        return await self._ingest_files(
            tenant_context=tenant_context,
            request=request,
            chunker=chunker,
            index_writer=index_writer,
            file_generator=connector.list_files(),
            extract_fn=connector.extract_text,
            make_source_url=BlobConnector.make_source_url,
            source_type="blob",
        )

    async def _ingest_sharepoint(
        self,
        tenant_context: "TenantContext",
        request: IngestionJobRequest,
        chunker: Chunker,
        index_writer: IndexWriter,
    ) -> tuple[int, list[str]]:
        from app.ingestion.connectors.sharepoint_connector import SharePointConnector

        connector = SharePointConnector(tenant_context)
        # SharePoint yields (web_url, filename, content_bytes)
        # web_url is already the canonical source_url
        return await self._ingest_files(
            tenant_context=tenant_context,
            request=request,
            chunker=chunker,
            index_writer=index_writer,
            file_generator=connector.list_files(),
            extract_fn=connector.extract_text,
            make_source_url=lambda path: path,  # web_url IS the source_url
            source_type="sharepoint",
        )

    async def _ingest_email(
        self,
        tenant_context: "TenantContext",
        request: IngestionJobRequest,
        chunker: Chunker,
        index_writer: IndexWriter,
    ) -> tuple[int, list[str]]:
        from app.ingestion.connectors.email_connector import EmailConnector

        connector = EmailConnector(tenant_context)
        errors: list[str] = []
        upserted = 0
        now = datetime.now(tz=timezone.utc)

        async for label, filename, content in connector.list_attachments():
            # label is "email_subject / attachment_name"
            # For email the "path" parameter to make_source_url needs message_id
            # which we derive from label hash for dedup purposes
            import hashlib as _hl

            msg_hash = _hl.sha256(label.encode()).hexdigest()[:16]
            source_url = EmailConnector.make_source_url(msg_hash, filename)
            c_hash = _content_hash(content)

            if not request.force_reingest:
                if not await index_writer.should_reingest(
                    source_url, tenant_context.tenant_id, c_hash
                ):
                    logger.debug(
                        "email_attachment_unchanged_skip",
                        filename=filename,
                        tenant_id=tenant_context.tenant_id,
                    )
                    continue

            try:
                text = connector.extract_text(filename, content)
                if not text.strip():
                    continue

                metadata = {
                    "source_type": "email",
                    "source_url": source_url,
                    "doc_title": label,
                    "tenant_id": tenant_context.tenant_id,
                    "page_num": None,
                    "ingested_at": now,
                }
                chunks = chunker.chunk(text, metadata)
                if not chunks:
                    continue

                count = await index_writer.upsert_chunks(
                    chunks, tenant_context.tenant_id, tenant_context.search_index_name
                )
                upserted += count
                await index_writer.mark_ingested(
                    source_url, tenant_context.tenant_id, c_hash, count
                )
            except Exception as exc:
                msg = f"Email attachment {filename}: {type(exc).__name__}: {exc}"
                logger.warning(
                    "email_attachment_ingestion_error",
                    filename=filename,
                    error=str(exc),
                    tenant_id=tenant_context.tenant_id,
                )
                errors.append(msg)

        return upserted, errors

    async def _ingest_sql(
        self,
        tenant_context: "TenantContext",
        request: IngestionJobRequest,
        chunker: Chunker,
        index_writer: IndexWriter,
    ) -> tuple[int, list[str]]:
        from app.ingestion.connectors.sql_connector import SqlConnector

        connector = SqlConnector(tenant_context)
        errors: list[str] = []
        upserted = 0
        now = datetime.now(tz=timezone.utc)

        try:
            schemas = await connector.extract_schema()
        except Exception as exc:
            msg = f"SQL schema extraction failed: {type(exc).__name__}: {exc}"
            logger.error(
                "sql_schema_extraction_failed",
                error=str(exc),
                tenant_id=tenant_context.tenant_id,
            )
            return 0, [msg]
        finally:
            await connector.close()

        for table_name, schema_text in schemas:
            source_url = SqlConnector.make_source_url(table_name)
            c_hash = _content_hash(schema_text.encode())

            if not request.force_reingest:
                if not await index_writer.should_reingest(
                    source_url, tenant_context.tenant_id, c_hash
                ):
                    logger.debug(
                        "sql_schema_unchanged_skip",
                        table=table_name,
                        tenant_id=tenant_context.tenant_id,
                    )
                    continue

            try:
                metadata = {
                    "source_type": "sql",
                    "source_url": source_url,
                    "doc_title": f"Schema: {table_name}",
                    "tenant_id": tenant_context.tenant_id,
                    "page_num": None,
                    "ingested_at": now,
                }
                chunks = chunker.chunk(schema_text, metadata)
                if not chunks:
                    continue

                count = await index_writer.upsert_chunks(
                    chunks, tenant_context.tenant_id, tenant_context.search_index_name
                )
                upserted += count
                await index_writer.mark_ingested(
                    source_url, tenant_context.tenant_id, c_hash, count
                )
            except Exception as exc:
                msg = f"SQL table {table_name}: {type(exc).__name__}: {exc}"
                errors.append(msg)
                logger.warning(
                    "sql_table_ingestion_error",
                    table=table_name,
                    error=str(exc),
                    tenant_id=tenant_context.tenant_id,
                )

        return upserted, errors

    async def _ingest_files(
        self,
        tenant_context: "TenantContext",
        request: IngestionJobRequest,
        chunker: Chunker,
        index_writer: IndexWriter,
        file_generator,
        extract_fn,
        make_source_url,
        source_type: str,
    ) -> tuple[int, list[str]]:
        """Generic file ingestion loop shared by blob and sharepoint connectors."""
        errors: list[str] = []
        upserted = 0
        now = datetime.now(tz=timezone.utc)
        file_count = 0

        async for path, filename, content in file_generator:
            file_count += 1
            source_url = make_source_url(path)
            c_hash = _content_hash(content)

            if not request.force_reingest:
                if not await index_writer.should_reingest(
                    source_url, tenant_context.tenant_id, c_hash
                ):
                    logger.debug(
                        "file_unchanged_skip",
                        source_url=source_url,
                        tenant_id=tenant_context.tenant_id,
                    )
                    continue

            try:
                text = extract_fn(filename, content)
                if not text.strip():
                    continue

                metadata = {
                    "source_type": source_type,
                    "source_url": source_url,
                    "doc_title": filename,
                    "tenant_id": tenant_context.tenant_id,
                    "page_num": None,
                    "ingested_at": now,
                }
                chunks = chunker.chunk(text, metadata)
                if not chunks:
                    continue

                count = await index_writer.upsert_chunks(
                    chunks, tenant_context.tenant_id, tenant_context.search_index_name
                )
                upserted += count
                await index_writer.mark_ingested(
                    source_url, tenant_context.tenant_id, c_hash, count
                )
                logger.debug(
                    "file_ingested",
                    source_url=source_url,
                    chunks=count,
                    tenant_id=tenant_context.tenant_id,
                )
            except Exception as exc:
                msg = f"{source_url}: {type(exc).__name__}: {exc}"
                errors.append(msg)
                logger.warning(
                    "file_ingestion_error",
                    source_url=source_url,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                    tenant_id=tenant_context.tenant_id,
                )

        logger.info(
            "file_ingestion_pass_complete",
            source_type=source_type,
            tenant_id=tenant_context.tenant_id,
            files_seen=file_count,
            chunks_upserted=upserted,
            errors=len(errors),
        )
        return upserted, errors
