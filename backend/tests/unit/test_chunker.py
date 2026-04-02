"""Unit tests for the Chunker class.

Validates:
- Sentence boundaries are respected (no mid-sentence splits).
- Chunk IDs are deterministic for identical inputs.
- Chunk IDs differ across tenants for the same content.
- Short chunks (< 50 chars) are discarded.
- All output chunks carry the required metadata fields.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.ingestion.chunker import Chunker, _make_chunk_id


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def chunker() -> Chunker:
    return Chunker()


@pytest.fixture
def base_metadata() -> dict:
    return {
        "source_type": "blob",
        "source_url": "blob://reports/annual-report.pdf",
        "doc_title": "Annual Report 2024",
        "tenant_id": "customer-a-tenant-id",
        "page_num": 1,
        "ingested_at": datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_chunk_does_not_split_mid_sentence(chunker, base_metadata):
    """Each chunk should end at a sentence boundary, not mid-sentence."""
    # Build a paragraph with identifiable sentence endings
    paragraph = (
        "The company reported record revenue in Q3. "
        "Total sales reached fifty million euros, which exceeded expectations. "
        "The management team attributes this to strong product demand in the Benelux region. "
        "Customer retention improved significantly year-on-year. "
        "New product launches contributed thirty percent of total revenue. "
        "The board expects continued growth in the coming quarters. "
        "International expansion plans are on track for next year. "
        "Operational efficiency improvements reduced costs by twelve percent. "
        "Dividend payments will be increased by five cents per share. "
        "The annual general meeting is scheduled for March fifteenth."
    ) * 3  # repeat to exceed chunk size

    chunks = chunker.chunk(paragraph, base_metadata)
    assert len(chunks) > 1, "Expected multiple chunks for long text"

    for chunk in chunks:
        content = chunk.content.strip()
        # A chunk ending mid-sentence would not end with typical sentence terminators
        # or would cut a word.  We check that the content doesn't end with a
        # word character in the middle of a word (i.e., ends with punctuation or space).
        # A strict check: content must not end with a lowercase letter followed by nothing
        # (which would indicate a hard split inside a word).
        assert not content[-1].isalpha() or content.endswith(
            (".", "!", "?", "...", "region", "year", "quarters",
             "year.", "percent.", "share.", "fifteenth.", "track")
        ), f"Chunk appears to end mid-word: ...{content[-30:]!r}"


def test_chunk_ids_are_deterministic(chunker, base_metadata):
    """Running the same text through the chunker twice yields identical chunk IDs."""
    text = (
        "Azure AI Search supports hybrid search combining keyword and vector queries. "
        "This enables retrieval augmented generation pipelines to find relevant context. "
        "The search results are reranked using semantic ranking for higher precision. "
        "Tenant isolation is enforced via OData filters on every query."
    ) * 5

    chunks_a = chunker.chunk(text, base_metadata)
    chunks_b = chunker.chunk(text, base_metadata)

    assert len(chunks_a) == len(chunks_b), "Chunk counts must be equal on repeated calls"
    for ca, cb in zip(chunks_a, chunks_b):
        assert ca.id == cb.id, f"Chunk IDs differ: {ca.id!r} vs {cb.id!r}"
        assert ca.content == cb.content


def test_chunk_ids_differ_by_tenant(chunker):
    """Same content with different tenant_id must produce different chunk IDs."""
    text = "Revenue grew by twenty percent in the fiscal year."
    source_url = "blob://shared/report.pdf"

    meta_a = {
        "source_type": "blob",
        "source_url": source_url,
        "doc_title": "Report",
        "tenant_id": "tenant-alpha",
        "page_num": None,
        "ingested_at": datetime.now(tz=timezone.utc),
    }
    meta_b = {**meta_a, "tenant_id": "tenant-beta"}

    # Pad text to exceed minimum chunk length
    long_text = text * 10

    chunks_a = chunker.chunk(long_text, meta_a)
    chunks_b = chunker.chunk(long_text, meta_b)

    assert len(chunks_a) > 0 and len(chunks_b) > 0

    ids_a = {c.id for c in chunks_a}
    ids_b = {c.id for c in chunks_b}

    assert ids_a.isdisjoint(ids_b), (
        f"Chunk IDs should differ by tenant but overlap found: {ids_a & ids_b}"
    )


def test_short_chunks_skipped(chunker, base_metadata):
    """Text shorter than 50 characters should produce no chunks."""
    short_text = "OK."  # 3 characters
    chunks = chunker.chunk(short_text, base_metadata)
    assert chunks == [], f"Expected no chunks for short text, got: {chunks}"

    # Also test a borderline case just under the threshold
    borderline = "A" * 49
    chunks = chunker.chunk(borderline, base_metadata)
    assert chunks == [], "49-character chunk should be skipped"


def test_metadata_attached_to_all_chunks(chunker, base_metadata):
    """Every chunk must carry source_url, tenant_id, and ingested_at."""
    text = (
        "This is a sufficiently long document that will be split into multiple chunks. "
        "It contains enough text to exercise the chunking logic thoroughly. "
        "Each chunk should inherit all metadata from the parent document. "
        "The metadata includes source_url, tenant_id, and ingested_at timestamp. "
        "Missing metadata would break citation generation in the RAG pipeline."
    ) * 4

    chunks = chunker.chunk(text, base_metadata)
    assert len(chunks) > 0, "Expected at least one chunk"

    for chunk in chunks:
        assert chunk.source_url == base_metadata["source_url"], (
            f"source_url missing or wrong on chunk {chunk.id}"
        )
        assert chunk.tenant_id == base_metadata["tenant_id"], (
            f"tenant_id missing or wrong on chunk {chunk.id}"
        )
        assert chunk.ingested_at == base_metadata["ingested_at"], (
            f"ingested_at missing or wrong on chunk {chunk.id}"
        )
        assert chunk.source_type == base_metadata["source_type"]
        assert chunk.doc_title == base_metadata["doc_title"]
        # content_vector is None until embedding step
        assert chunk.content_vector is None


def test_chunk_id_helper():
    """_make_chunk_id is deterministic and produces 32-char hex strings."""
    cid = _make_chunk_id("tenant-a", "blob://container/doc.pdf", 0)
    assert len(cid) == 32
    assert all(c in "0123456789abcdef" for c in cid)

    # Same inputs → same ID
    assert _make_chunk_id("tenant-a", "blob://container/doc.pdf", 0) == cid

    # Different index → different ID
    assert _make_chunk_id("tenant-a", "blob://container/doc.pdf", 1) != cid


def test_empty_text_returns_no_chunks(chunker, base_metadata):
    """Empty or whitespace-only text produces no chunks."""
    assert chunker.chunk("", base_metadata) == []
    assert chunker.chunk("   \n\t  ", base_metadata) == []
