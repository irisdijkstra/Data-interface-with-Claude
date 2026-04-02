import hashlib
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class IngestionSource(str, Enum):
    BLOB = "blob"
    SQL = "sql"
    SHAREPOINT = "sharepoint"
    EMAIL = "email"


class IngestionJobRequest(BaseModel):
    sources: list[IngestionSource] = Field(
        default_factory=lambda: list(IngestionSource)
    )
    force_reingest: bool = False
    # tenant_id is intentionally absent — injected from validated JWT


class ChunkDocument(BaseModel):
    id: str  # deterministic: sha256(tenant_id + source_id + chunk_index)
    tenant_id: str
    content: str
    content_vector: list[float] | None = None  # populated after embedding call
    source_type: str
    source_url: str
    doc_title: str
    page_num: int | None = None
    ingested_at: datetime
    metadata_json: str  # JSON-serialised dict of arbitrary extra metadata

    @staticmethod
    def make_id(tenant_id: str, source_id: str, chunk_index: int) -> str:
        raw = f"{tenant_id}:{source_id}:{chunk_index}"
        return hashlib.sha256(raw.encode()).hexdigest()


class IngestionResult(BaseModel):
    job_id: str
    tenant_id: str
    sources_processed: list[IngestionSource]
    chunks_upserted: int
    errors: list[str]
    started_at: datetime
    completed_at: datetime | None = None
