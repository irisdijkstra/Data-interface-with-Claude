"""SearchService — Azure AI Search hybrid search with mandatory tenant isolation.

Security invariants:
- tenant_id in the OData filter comes EXCLUSIVELY from TenantContext.tenant_id.
  There is NO external parameter that can override or remove it.
- source_type_filter is validated against an explicit allowlist before being
  appended to the filter — arbitrary user strings are NEVER interpolated.
- The SearchClient is scoped to the tenant's search index name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from azure.identity.aio import DefaultAzureCredential
from azure.search.documents.aio import SearchClient
from azure.search.documents.models import VectorizedQuery

from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.config import Settings
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

# Allowlist for source_type_filter — any value not in this set is silently ignored.
_ALLOWED_SOURCE_TYPES: frozenset[str] = frozenset(
    {"blob", "sql", "sharepoint", "email"}
)

_VECTOR_FIELD_NAME = "content_vector"
_SEMANTIC_CONFIG_NAME = "default"


@dataclass
class SearchResult:
    """A single search result returned by SearchService.search()."""

    index: int  # 1-based citation number
    score: float
    content: str
    source_url: str
    doc_title: str
    source_type: str
    page_num: int | None


class SearchService:
    """Hybrid (keyword + vector) search against a tenant-scoped Azure AI Search index."""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings
        self._credential = DefaultAzureCredential()
        # Clients are created per-search-call because each tenant may have a
        # different index name.  The credential is shared.

    def _make_client(self, index_name: str) -> SearchClient:
        return SearchClient(
            endpoint=self._settings.AZURE_SEARCH_ENDPOINT,
            index_name=index_name,
            credential=self._credential,
        )

    def _build_filter(
        self,
        tenant_context: "TenantContext",
        source_type_filter: str | None,
    ) -> str:
        """Build the OData filter string.

        The tenant_id clause is ALWAYS first and cannot be removed.
        source_type is ONLY appended if it is in the explicit allowlist.
        """
        # tenant_id comes from the validated TenantContext — never user input.
        tenant_clause = f"tenant_id eq '{tenant_context.tenant_id}'"

        if source_type_filter is None or source_type_filter not in _ALLOWED_SOURCE_TYPES:
            return tenant_clause

        # Safe to append because the value is from the allowlist.
        return f"{tenant_clause} and source_type eq '{source_type_filter}'"

    async def search(
        self,
        query: str,
        query_vector: list[float],
        tenant_context: "TenantContext",
        top_k: int = 8,
        source_type_filter: str | None = None,
    ) -> list[SearchResult]:
        """Perform hybrid search scoped strictly to the tenant.

        Args:
            query: Free-text query string.
            query_vector: Embedded representation of *query*.
            tenant_context: Runtime tenant context; provides tenant_id and index_name.
            top_k: Maximum number of results to return.
            source_type_filter: Optional source type to filter on.  Must be one of
                "blob", "sql", "sharepoint", "email"; otherwise ignored.

        Returns:
            Ordered list of SearchResult objects (best first).
        """
        odata_filter = self._build_filter(tenant_context, source_type_filter)

        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=top_k,
            fields=_VECTOR_FIELD_NAME,
        )

        logger.debug(
            "search_executing",
            index_name=tenant_context.search_index_name,
            tenant_id=tenant_context.tenant_id,
            top_k=top_k,
            has_source_filter=source_type_filter is not None,
        )

        results: list[SearchResult] = []
        async with self._make_client(tenant_context.search_index_name) as client:
            search_results = await client.search(
                search_text=query,
                vector_queries=[vector_query],
                filter=odata_filter,
                top=top_k,
                query_type="semantic",
                semantic_configuration_name=_SEMANTIC_CONFIG_NAME,
                select=[
                    "content",
                    "source_url",
                    "doc_title",
                    "source_type",
                    "page_num",
                    "tenant_id",
                ],
            )

            idx = 1
            async for result in search_results:
                score = result.get("@search.reranker_score") or result.get("@search.score", 0.0)
                results.append(
                    SearchResult(
                        index=idx,
                        score=float(score),
                        content=result.get("content", ""),
                        source_url=result.get("source_url", ""),
                        doc_title=result.get("doc_title", ""),
                        source_type=result.get("source_type", ""),
                        page_num=result.get("page_num"),
                    )
                )
                idx += 1

        logger.debug(
            "search_complete",
            tenant_id=tenant_context.tenant_id,
            result_count=len(results),
        )
        return results

    async def close(self) -> None:
        await self._credential.close()
