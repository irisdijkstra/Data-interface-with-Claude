"""GenerationService — streaming GPT-4o completions via private endpoint.

Security invariants:
- Client uses DefaultAzureCredential; no API key in code.
- Endpoint comes from Settings only (private endpoint — no public fallback).
- Model answer is constrained to provided context via system prompt.
- JSON output is validated against ChatResponse schema before yielding.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from azure.identity.aio import DefaultAzureCredential
from openai import AsyncAzureOpenAI, RateLimitError, APIStatusError
from openai._exceptions import APITimeoutError

from app.models.chat import (
    ChatResponse,
    Citation,
    ConversationMessage,
    MessageRole,
    StreamEvent,
    VisualizationSpec,
)
from app.utils.logging import get_logger
from app.utils.retry import retry_async

if TYPE_CHECKING:
    from app.config import Settings
    from app.services.search import SearchResult

logger = get_logger(__name__)

_MAX_HISTORY_TURNS = 5
_CONTEXT_SEPARATOR = "\n\n"


class GenerationService:
    """Streams structured JSON answers grounded in retrieved context chunks."""

    SYSTEM_PROMPT_TEMPLATE: str = """You are a knowledgeable assistant for {tenant_display_name}.
Your task is to answer the user's question using ONLY the context provided below.

Rules you must follow without exception:
1. Answer exclusively from the provided context. Do not invent facts, numbers, or references.
2. Respond in the same language as the user's question (Dutch or English).
3. Never fabricate citations, page numbers, or source URLs.
4. If the context does not contain enough information to answer, say so clearly.
5. For numerical calculations, list every calculation step explicitly.
6. Always output valid JSON conforming exactly to the schema below — nothing else.

Output JSON schema:
{{
  "answer": "<your full answer as a string>",
  "citations": [
    {{
      "index": <int — must match a [N] marker in your answer>,
      "source_url": "<exact source_url from context>",
      "doc_title": "<exact doc_title from context>",
      "source_type": "<blob|sql|sharepoint|email>",
      "page_num": <int or null>
    }}
  ],
  "visualization_spec": null,
  "calculation_steps": ["<step 1>", "<step 2>"] or null,
  "follow_up_questions": ["<question 1>", "<question 2>", "<question 3>"]
}}

Context:
{context}
"""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings
        self._credential = DefaultAzureCredential()
        self._client: AsyncAzureOpenAI | None = None

    async def _get_client(self) -> AsyncAzureOpenAI:
        if self._client is None:
            async def _token_provider() -> str:
                token = await self._credential.get_token(
                    "https://cognitiveservices.azure.com/.default"
                )
                return token.token

            self._client = AsyncAzureOpenAI(
                azure_endpoint=self._settings.AZURE_OPENAI_ENDPOINT,
                azure_ad_token_provider=_token_provider,
                api_version="2024-02-01",
            )
        return self._client

    @staticmethod
    def _build_context_string(chunks: list["SearchResult"]) -> str:
        """Format retrieved chunks into numbered context blocks."""
        parts: list[str] = []
        for chunk in chunks:
            page_info = f" (page {chunk.page_num})" if chunk.page_num else ""
            parts.append(
                f"[{chunk.index}] Source: {chunk.source_url}{page_info}\n"
                f"Title: {chunk.doc_title}\n"
                f"{chunk.content}"
            )
        return _CONTEXT_SEPARATOR.join(parts)

    @staticmethod
    def _build_history_messages(
        history: list[ConversationMessage],
        max_turns: int,
    ) -> list[dict]:
        """Convert the last N conversation turns into OpenAI message dicts."""
        messages: list[dict] = []
        # Take the last max_turns pairs (each turn = user + assistant)
        recent = history[-(max_turns * 2):]
        for msg in recent:
            messages.append({"role": msg.role.value, "content": msg.content})
        return messages

    async def stream_completion(
        self,
        user_question: str,
        context_chunks: list["SearchResult"],
        sql_results: str | None,
        conversation_history: list[ConversationMessage],
        tenant_display_name: str,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream a structured JSON completion from GPT-4o.

        Yields:
            StreamEvent(event="token", data=<token_string>) for each streamed token.
            StreamEvent(event="structured", data=<full_json_string>) when done.
            StreamEvent(event="error", data=<message>) on failure.
        """
        context_str = self._build_context_string(context_chunks)
        if sql_results:
            context_str += f"\n\n[SQL Query Results]\n{sql_results}"

        system_content = self.SYSTEM_PROMPT_TEMPLATE.format(
            tenant_display_name=tenant_display_name,
            context=context_str,
        )

        history_messages = self._build_history_messages(
            conversation_history, _MAX_HISTORY_TURNS
        )

        messages: list[dict] = (
            [{"role": "system", "content": system_content}]
            + history_messages
            + [{"role": "user", "content": user_question}]
        )

        accumulated = ""
        try:
            async for event in self._stream_with_retry(messages):
                yield event
                if event.event == "token":
                    accumulated += event.data

        except Exception as exc:
            logger.error("generation_stream_failed", error=str(exc), exc_type=type(exc).__name__)
            yield StreamEvent(event="error", data=f"Generation failed: {type(exc).__name__}")
            return

        # Parse and validate accumulated JSON
        try:
            raw = json.loads(accumulated)
            chat_response = _parse_chat_response(raw)
            yield StreamEvent(event="structured", data=chat_response.model_dump_json())
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            logger.error("generation_json_parse_failed", error=str(exc))
            yield StreamEvent(event="error", data="Failed to parse structured response")

    @retry_async(
        max_attempts=3,
        base_delay=1.0,
        max_delay=20.0,
        exceptions=(RateLimitError, APITimeoutError, APIStatusError),
    )
    async def _stream_with_retry(
        self, messages: list[dict]
    ) -> AsyncGenerator[StreamEvent, None]:
        """Inner streaming call — decorated for retry on transient errors."""
        client = await self._get_client()
        stream = await client.chat.completions.create(
            model=self._settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
            messages=messages,  # type: ignore[arg-type]
            response_format={"type": "json_object"},
            stream=True,
            temperature=0.0,
            max_tokens=2048,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield StreamEvent(event="token", data=delta.content)

    async def close(self) -> None:
        await self._credential.close()
        if self._client is not None:
            await self._client.close()


def _parse_chat_response(raw: dict) -> ChatResponse:
    """Parse raw JSON dict into a validated ChatResponse.

    Raises ValueError if required fields are missing or malformed.
    """
    answer = raw.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("'answer' field missing or empty")

    citations: list[Citation] = []
    for item in raw.get("citations", []):
        if not isinstance(item, dict):
            continue
        try:
            citations.append(
                Citation(
                    index=int(item["index"]),
                    source_url=str(item["source_url"]),
                    doc_title=str(item["doc_title"]),
                    source_type=str(item["source_type"]),
                    page_num=item.get("page_num"),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue  # skip malformed citations; don't crash the whole response

    viz_raw = raw.get("visualization_spec")
    visualization_spec: VisualizationSpec | None = None
    if isinstance(viz_raw, dict) and viz_raw:
        try:
            visualization_spec = VisualizationSpec(
                type=viz_raw["type"],
                echarts_option=viz_raw["echarts_option"],
            )
        except (KeyError, ValueError):
            visualization_spec = None

    calc_steps = raw.get("calculation_steps")
    if not isinstance(calc_steps, list):
        calc_steps = None

    follow_ups = raw.get("follow_up_questions", [])
    if not isinstance(follow_ups, list):
        follow_ups = []

    # conversation_id is set by the pipeline after the response is assembled
    return ChatResponse(
        conversation_id="",  # filled in by RagPipeline
        answer=answer,
        citations=citations,
        visualization_spec=visualization_spec,
        calculation_steps=calc_steps,
        follow_up_questions=follow_ups,
    )
