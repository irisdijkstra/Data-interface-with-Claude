"""RagPipeline — orchestrates embedding → search → SQL → generation → visualization.

Security invariants:
- tenant_id flows from TenantContext (JWT-validated) throughout.
- SearchService enforces tenant filter internally — not re-checked here.
- Conversation save is fire-and-forget; errors do not affect the stream.
- User query content is never logged at INFO level.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from app.models.chat import ChatResponse, ConversationMessage, MessageRole, StreamEvent
from app.services.conversation import ConversationService
from app.services.embedding import EmbeddingService
from app.services.generation import GenerationService
from app.services.search import SearchResult, SearchService
from app.services.sql_query import SqlQueryService
from app.services.visualization import VisualizationService
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.config import Settings
    from app.models.chat import ChatRequest
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

# Keywords that suggest a SQL-answerable numeric question — bilingual
_SQL_NUMERIC_KEYWORDS = frozenset({
    "hoeveel", "totaal", "gemiddeld", "som", "aantal", "max", "min",
    "how many", "total", "average", "sum", "count", "maximum", "minimum",
    "revenue", "omzet", "sales", "verkoop", "orders", "klanten", "customers",
})


def _question_has_numeric_intent(question: str) -> bool:
    """Quick heuristic: does the question look like it needs aggregate data?"""
    lower = question.lower()
    return any(kw in lower for kw in _SQL_NUMERIC_KEYWORDS)


def _extract_schema_context(results: list[SearchResult]) -> str | None:
    """Extract schema chunks (source_type == 'sql') from search results."""
    schema_chunks = [r for r in results if r.source_type == "sql"]
    if not schema_chunks:
        return None
    return "\n\n".join(chunk.content for chunk in schema_chunks)


class RagPipeline:
    """End-to-end RAG pipeline: retrieval → optional SQL → generation → visualization."""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings
        self._embedding = EmbeddingService(settings)
        self._search = SearchService(settings)
        self._generation = GenerationService(settings)
        self._sql = SqlQueryService(settings)
        self._visualization = VisualizationService(settings)
        self._conversation = ConversationService(settings)

    async def process_query(
        self,
        request: "ChatRequest",
        tenant_context: "TenantContext",
        user_id: str,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Run the full RAG pipeline and yield StreamEvents.

        Step sequence:
        1. Load conversation history.
        2. Embed the question.
        3. Hybrid search (tenant filter enforced inside SearchService).
        4. Optionally run NL-to-SQL for numeric questions.
        5. Stream generation.
        6. Optionally build visualization spec.
        7. Save conversation turn (fire and forget).
        """
        conversation_id = request.conversation_id or str(uuid.uuid4())
        tenant_id = tenant_context.tenant_id

        logger.info(
            "rag_pipeline_start",
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            # question intentionally omitted at INFO level
        )

        # Step 1 — Load conversation history
        try:
            history: list[ConversationMessage] = await self._conversation.get_history(
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                max_turns=self._settings.MAX_HISTORY_TURNS,
            )
        except Exception as exc:
            logger.warning("history_load_failed", error=str(exc), tenant_id=tenant_id)
            history = []

        # Step 2 — Embed the question
        try:
            query_vector = await self._embedding.embed(request.question)
        except Exception as exc:
            logger.error("embedding_failed", error=str(exc), tenant_id=tenant_id)
            yield StreamEvent(event="error", data="Failed to embed question")
            return

        logger.debug("embedding_complete", tenant_id=tenant_id, conversation_id=conversation_id)

        # Step 3 — Hybrid search (tenant filter enforced inside SearchService)
        try:
            search_results: list[SearchResult] = await self._search.search(
                query=request.question,
                query_vector=query_vector,
                tenant_context=tenant_context,
                top_k=8,
            )
        except Exception as exc:
            logger.error("search_failed", error=str(exc), tenant_id=tenant_id)
            yield StreamEvent(event="error", data="Search failed")
            return

        logger.info(
            "search_complete",
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            result_count=len(search_results),
        )

        # Step 4 — Classify for SQL and run NL-to-SQL if applicable
        sql_results: str | None = None
        schema_context = _extract_schema_context(search_results)

        if schema_context and _question_has_numeric_intent(request.question):
            logger.info(
                "sql_query_applicable",
                tenant_id=tenant_id,
                conversation_id=conversation_id,
            )
            try:
                sql_results = await self._sql.run_nl_query(
                    question=request.question,
                    tenant_context=tenant_context,
                    schema_context=schema_context,
                )
            except Exception as exc:
                logger.warning(
                    "sql_query_failed_non_fatal",
                    error=str(exc),
                    tenant_id=tenant_id,
                )
                sql_results = None

        # Step 5 — Stream generation, collect final structured response
        final_response: ChatResponse | None = None
        accumulated_answer = ""

        async for event in self._generation.stream_completion(
            user_question=request.question,
            context_chunks=search_results,
            sql_results=sql_results,
            conversation_history=history,
            tenant_display_name=tenant_context.display_name,
        ):
            if event.event == "token":
                accumulated_answer += event.data
                yield event
            elif event.event == "structured":
                # Parse the structured event to attach conversation_id and
                # optionally add a visualization spec.
                import json as _json
                try:
                    raw = _json.loads(event.data)
                    final_response = ChatResponse.model_validate(raw)
                    final_response.conversation_id = conversation_id
                except Exception as exc:
                    logger.error(
                        "structured_response_parse_failed",
                        error=str(exc),
                        tenant_id=tenant_id,
                    )
                    yield event
                    return

                # Step 6 — Optionally build visualization spec
                if self._visualization.classify_query(
                    request.question,
                    final_response.answer,
                    sql_results,
                ):
                    try:
                        viz_spec = await self._visualization.build_spec(
                            answer=final_response.answer,
                            sql_results=sql_results,
                            question=request.question,
                        )
                        if viz_spec is not None:
                            final_response.visualization_spec = viz_spec
                    except Exception as exc:
                        logger.warning(
                            "visualization_build_failed",
                            error=str(exc),
                            tenant_id=tenant_id,
                        )

                # Yield the final enriched structured event
                yield StreamEvent(
                    event="structured",
                    data=final_response.model_dump_json(),
                )
            else:
                # error event — propagate as-is
                yield event
                return

        # Step 7 — Save conversation turn (fire and forget)
        if final_response is not None:
            asyncio.ensure_future(
                self._conversation.save_turn(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    user_message=request.question,
                    assistant_response=final_response,
                )
            )

        logger.info(
            "rag_pipeline_complete",
            tenant_id=tenant_id,
            conversation_id=conversation_id,
        )

    async def close(self) -> None:
        await asyncio.gather(
            self._embedding.close(),
            self._search.close(),
            self._generation.close(),
            self._sql.close(),
            self._visualization.close(),
            self._conversation.close(),
            return_exceptions=True,
        )
