"""VisualizationService — ECharts option generation from answer + SQL results.

Supports chart types: bar, line, pie, scatter, table.
Uses Azure OpenAI to generate ECharts JSON; validates structure before returning.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from azure.identity.aio import DefaultAzureCredential
from openai import AsyncAzureOpenAI, RateLimitError, APIStatusError
from openai._exceptions import APITimeoutError

from app.models.chat import VisualizationSpec
from app.utils.logging import get_logger
from app.utils.retry import retry_async

if TYPE_CHECKING:
    from app.config import Settings

logger = get_logger(__name__)

# Keywords that suggest a chart is useful — bilingual (Dutch + English)
_NUMERIC_PATTERNS = re.compile(
    r"\b(\d[\d,\.]*\s*(%|euro|eur|€|\$|dollar|procent|percent|kg|ton|mb|gb)?"
    r"|\d+\s*(miljoen|million|duizend|thousand|k|m|b))\b",
    re.IGNORECASE,
)
_TREND_KEYWORDS = re.compile(
    r"\b(trend|over\s+time|per\s+(maand|kwartaal|jaar|week|month|quarter|year|week)|"
    r"historisch|historical|verloop|groei|growth|toename|increase|afname|decrease|"
    r"vergelijking|comparison|versus|vs\.?|tegenover|between|"
    r"highest|lowest|top|bottom|ranking|rangschikking|"
    r"quarter|kwartaal|jaarlijks|annually|maandelijks|monthly)\b",
    re.IGNORECASE,
)

_VALID_CHART_TYPES = frozenset({"bar", "line", "pie", "scatter", "table"})

_ECHARTS_PROMPT = """You are an ECharts expert.  Given an answer and optional SQL data, produce
a single ECharts `option` object as valid JSON that best visualises the data.

Rules:
- Choose the most appropriate chart type from: bar, line, pie, scatter, table.
- Output ONLY a JSON object with two top-level keys:
    "type": one of bar|line|pie|scatter|table
    "echarts_option": the complete ECharts option object
- For bar/line: include xAxis (with data array) and yAxis, and a series array.
- For pie: include a series array where series[0].data is [{name, value}, ...].
- For table: include columns (array of strings) and rows (array of arrays).
- Use meaningful labels and titles.
- Never include JavaScript functions — only JSON-serialisable values.
- Output nothing else — no explanation, no markdown.

Answer:
{answer}

SQL results (may be empty):
{sql_results}

Question asked:
{question}
"""


class VisualizationService:
    """Classifies queries and generates ECharts option specs."""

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

    def classify_query(
        self,
        question: str,
        answer: str,
        sql_results: str | None,
    ) -> bool:
        """Return True if a visualisation is warranted for this response.

        Heuristic: the answer contains numeric data AND either the question
        contains trend/comparison keywords or SQL results are present.
        """
        has_numbers = bool(_NUMERIC_PATTERNS.search(answer))
        has_trend_keywords = bool(_TREND_KEYWORDS.search(question))
        has_sql = sql_results is not None and sql_results.strip() not in ("", "No results found.")

        return has_numbers and (has_trend_keywords or has_sql)

    @retry_async(
        max_attempts=2,
        base_delay=0.5,
        max_delay=10.0,
        exceptions=(RateLimitError, APITimeoutError, APIStatusError),
    )
    async def _generate_echarts_json(
        self, answer: str, sql_results: str | None, question: str
    ) -> str:
        """Call GPT-4o to produce an ECharts option JSON string."""
        client = await self._get_client()
        prompt = _ECHARTS_PROMPT.format(
            answer=answer,
            sql_results=sql_results or "(none)",
            question=question,
        )
        response = await client.chat.completions.create(
            model=self._settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=1024,
        )
        return response.choices[0].message.content or "{}"

    @staticmethod
    def _validate_echarts_option(
        chart_type: str, echarts_option: dict
    ) -> bool:
        """Validate that the ECharts option has the required keys for its type."""
        if chart_type in ("bar", "line"):
            return "xAxis" in echarts_option and "yAxis" in echarts_option and "series" in echarts_option
        if chart_type == "pie":
            series = echarts_option.get("series", [])
            if not series or not isinstance(series, list):
                return False
            return "data" in series[0]
        if chart_type == "scatter":
            series = echarts_option.get("series", [])
            return bool(series)
        if chart_type == "table":
            return "columns" in echarts_option and "rows" in echarts_option
        return False

    async def build_spec(
        self,
        answer: str,
        sql_results: str | None,
        question: str,
    ) -> VisualizationSpec | None:
        """Generate a VisualizationSpec or return None if generation fails.

        Returns None on any parse or validation error — never raises.
        """
        try:
            raw_json = await self._generate_echarts_json(answer, sql_results, question)
        except Exception as exc:
            logger.warning(
                "visualization_generation_failed",
                error=str(exc),
                exc_type=type(exc).__name__,
            )
            return None

        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            logger.warning("visualization_json_parse_failed", error=str(exc))
            return None

        chart_type = parsed.get("type", "")
        echarts_option = parsed.get("echarts_option", {})

        if chart_type not in _VALID_CHART_TYPES:
            logger.warning("visualization_invalid_type", chart_type=chart_type)
            return None

        if not isinstance(echarts_option, dict) or not echarts_option:
            logger.warning("visualization_empty_echarts_option")
            return None

        if not self._validate_echarts_option(chart_type, echarts_option):
            logger.warning(
                "visualization_validation_failed",
                chart_type=chart_type,
                keys=list(echarts_option.keys()),
            )
            return None

        return VisualizationSpec(
            type=chart_type,  # type: ignore[arg-type]
            echarts_option=echarts_option,
        )

    async def close(self) -> None:
        await self._credential.close()
        if self._client is not None:
            await self._client.close()
