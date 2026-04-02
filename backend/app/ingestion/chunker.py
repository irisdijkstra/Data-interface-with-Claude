"""Chunker — splits documents into overlapping chunks for embedding.

Uses RecursiveCharacterTextSplitter (chunk_size=512, chunk_overlap=50).
Sentence boundaries are respected via nltk.sent_tokenize pre-split.
Chunk IDs are deterministic: sha256(tenant_id + source_url + str(index)).
Short chunks (< 50 chars) are discarded as boilerplate/noise.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models.ingestion import ChunkDocument
from app.utils.logging import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)

_CHUNK_SIZE = 512
_CHUNK_OVERLAP = 50
_MIN_CHUNK_LENGTH = 50


def _make_chunk_id(tenant_id: str, source_url: str, chunk_index: int) -> str:
    """Deterministic chunk ID: sha256(tenant_id + source_url + str(index))[:32]."""
    raw = f"{tenant_id}{source_url}{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _presplit_into_sentences(text: str) -> list[str]:
    """Split text into sentences using nltk.  Falls back to the raw text on failure."""
    try:
        import nltk

        # Download punkt tokenizer data if not already present (silent in production)
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        sentences = nltk.sent_tokenize(text)
        return sentences
    except Exception as exc:
        logger.warning("nltk_sentence_tokenize_failed", error=str(exc))
        return [text]


class Chunker:
    """Chunks document text into overlapping segments suitable for embedding."""

    def __init__(self) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=_CHUNK_SIZE,
            chunk_overlap=_CHUNK_OVERLAP,
            length_function=len,
            # Sentence boundaries are handled by pre-splitting; use paragraph/newline
            # separators inside each sentence block.
            separators=["\n\n", "\n", " ", ""],
        )

    def chunk(self, text: str, metadata: dict) -> list[ChunkDocument]:
        """Split *text* into chunks and attach *metadata* to each.

        Args:
            text: Raw extracted text from a document.
            metadata: Dict containing at minimum:
                - source_type (str)
                - source_url (str)
                - doc_title (str)
                - tenant_id (str)
                - page_num (int | None)

        Returns:
            List of ChunkDocument objects.  Short chunks are silently dropped.
        """
        if not text or not text.strip():
            return []

        tenant_id: str = metadata.get("tenant_id", "")
        source_url: str = metadata.get("source_url", "")
        doc_title: str = metadata.get("doc_title", "")
        source_type: str = metadata.get("source_type", "")
        page_num = metadata.get("page_num")
        ingested_at: datetime = metadata.get(
            "ingested_at", datetime.now(tz=timezone.utc)
        )

        # Pre-split into sentences to avoid breaking mid-sentence
        sentences = _presplit_into_sentences(text)
        # Re-join sentences into paragraph blocks for the splitter
        joined = "\n".join(sentences)

        raw_chunks: list[str] = self._splitter.split_text(joined)

        documents: list[ChunkDocument] = []
        chunk_index = 0

        for raw_chunk in raw_chunks:
            clean = raw_chunk.strip()
            if len(clean) < _MIN_CHUNK_LENGTH:
                logger.debug(
                    "chunk_skipped_too_short",
                    length=len(clean),
                    source_url=source_url,
                )
                continue

            chunk_id = _make_chunk_id(tenant_id, source_url, chunk_index)

            import json as _json

            # Extra metadata fields beyond what ChunkDocument has as first-class attrs
            extra_meta = {
                k: v
                for k, v in metadata.items()
                if k not in {
                    "source_type", "source_url", "doc_title",
                    "tenant_id", "page_num", "ingested_at",
                }
            }

            doc = ChunkDocument(
                id=chunk_id,
                tenant_id=tenant_id,
                content=clean,
                content_vector=None,  # populated by IndexWriter
                source_type=source_type,
                source_url=source_url,
                doc_title=doc_title,
                page_num=page_num,
                ingested_at=ingested_at,
                metadata_json=_json.dumps(extra_meta),
            )
            documents.append(doc)
            chunk_index += 1

        logger.debug(
            "chunking_complete",
            source_url=source_url,
            input_length=len(text),
            chunk_count=len(documents),
        )
        return documents
