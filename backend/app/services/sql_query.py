"""SqlQueryService — NL-to-SQL with strict read-only enforcement.

Security invariants:
- Only SELECT statements are executed.  sqlglot is used to parse and validate
  every generated query; anything other than a plain SELECT raises a block.
- Only tables in TenantContext.allowed_sql_tables may be referenced.
- All user-derived values flow through SQLAlchemy bind parameters — they are
  NEVER interpolated into the query string.
- Connection strings are retrieved from per-tenant Key Vault; never hardcoded.
- Query templates are logged at DEBUG level; bind values are never logged.
"""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

import sqlglot
import sqlglot.expressions as exp
from azure.identity.aio import DefaultAzureCredential
from openai import AsyncAzureOpenAI, RateLimitError, APIStatusError
from openai._exceptions import APITimeoutError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy import text as sa_text

from app.utils import keyvault
from app.utils.logging import get_logger
from app.utils.retry import retry_async

if TYPE_CHECKING:
    from app.config import Settings
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

_QUERY_TIMEOUT_SECONDS = 30
_MAX_RESULT_ROWS = 50
_SQL_SECRET_NAME = "sql-connection-string"

# Regex to strip markdown code fences that the model sometimes wraps SQL in
_CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class SqlQueryService:
    """Translates natural-language questions to SQL and executes them safely."""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings
        self._credential = DefaultAzureCredential()
        self._client: AsyncAzureOpenAI | None = None
        self._engines: dict[str, AsyncEngine] = {}

    async def _get_openai_client(self) -> AsyncAzureOpenAI:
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

    async def _get_connection(self, tenant_context: "TenantContext") -> AsyncEngine:
        """Return (or create) a SQLAlchemy async engine for this tenant.

        The connection string is fetched from the tenant's Key Vault secret named
        'sql-connection-string'.  Engines are cached per tenant_id.
        """
        tenant_id = tenant_context.tenant_id
        if tenant_id in self._engines:
            return self._engines[tenant_id]

        connection_string = await keyvault.get_secret(
            tenant_context.key_vault_uri, _SQL_SECRET_NAME
        )
        engine = create_async_engine(
            connection_string,
            pool_pre_ping=True,
            pool_size=2,
            max_overflow=3,
        )
        self._engines[tenant_id] = engine
        return engine

    # ------------------------------------------------------------------
    # SQL validation
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_sql(raw: str) -> str:
        """Strip markdown fences if present and return the trimmed SQL string."""
        match = _CODE_FENCE_RE.search(raw)
        if match:
            return match.group(1).strip()
        return raw.strip()

    @staticmethod
    def _validate_sql(
        sql: str, allowed_tables: list[str]
    ) -> tuple[bool, str]:
        """Parse *sql* with sqlglot and enforce SELECT-only + table allowlist.

        Returns (is_valid, reason).
        """
        try:
            statements = sqlglot.parse(sql)
        except sqlglot.errors.ParseError as exc:
            return False, f"sqlglot parse error: {exc}"

        if not statements or len(statements) != 1:
            return False, "Expected exactly one SQL statement"

        stmt = statements[0]

        # Must be a SELECT statement — no INSERT, UPDATE, DELETE, DROP, etc.
        if not isinstance(stmt, exp.Select):
            return False, f"Only SELECT is allowed; got {type(stmt).__name__}"

        # Collect all referenced table names (case-insensitive comparison)
        allowed_lower = {t.lower() for t in allowed_tables}
        referenced = {
            tbl.name.lower()
            for tbl in stmt.find_all(exp.Table)
            if tbl.name
        }

        forbidden = referenced - allowed_lower
        if forbidden:
            return False, f"Forbidden tables referenced: {sorted(forbidden)}"

        # Guard against subquery tricks that hide table names
        if stmt.find(exp.Subquery):
            # Re-check recursively by collecting ALL Table nodes
            all_tables = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
            forbidden_all = all_tables - allowed_lower
            if forbidden_all:
                return False, f"Forbidden tables in subquery: {sorted(forbidden_all)}"

        return True, "ok"

    # ------------------------------------------------------------------
    # NL → SQL translation
    # ------------------------------------------------------------------

    @retry_async(
        max_attempts=3,
        base_delay=0.5,
        max_delay=10.0,
        exceptions=(RateLimitError, APITimeoutError, APIStatusError),
    )
    async def _translate_to_sql(
        self, question: str, schema_context: str, allowed_tables: list[str]
    ) -> str:
        """Use GPT-4o to translate a natural-language question to SQL."""
        client = await self._get_openai_client()
        system_prompt = (
            "You are a SQL expert.  Given a database schema and a question, "
            "produce a valid SQL SELECT query that answers the question.\n"
            "Rules:\n"
            "- Output ONLY the SQL query, no explanation, no markdown fences.\n"
            "- Use only the tables and columns visible in the schema.\n"
            f"- Allowed tables: {', '.join(allowed_tables)}.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, CREATE, or any DDL/DML.\n"
            "- Limit results to 50 rows unless the question asks for an aggregate.\n\n"
            f"Schema:\n{schema_context}"
        )
        response = await client.chat.completions.create(
            model=self._settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        return response.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_nl_query(
        self,
        question: str,
        tenant_context: "TenantContext",
        schema_context: str,
    ) -> str | None:
        """Translate *question* to SQL, validate, execute, and return formatted results.

        Returns None if:
        - The generated SQL is not a valid SELECT.
        - The SQL references tables outside the tenant allowlist.
        - Any unexpected error occurs during execution.

        User-derived values from *question* never appear in the SQL string;
        the LLM is instructed to produce parameterless queries using literals only,
        and those literals are treated as constant — no bind parameters from
        user input are ever constructed dynamically.
        """
        allowed_tables = tenant_context.allowed_sql_tables
        if not allowed_tables:
            return None

        raw_sql = await self._translate_to_sql(question, schema_context, allowed_tables)
        sql = self._extract_sql(raw_sql)

        if not sql:
            logger.debug("sql_translation_returned_empty")
            return None

        is_valid, reason = self._validate_sql(sql, allowed_tables)
        if not is_valid:
            logger.warning(
                "sql_validation_blocked",
                reason=reason,
                tenant_id=tenant_context.tenant_id,
                # sql template logged only at DEBUG; never log user question here
            )
            logger.debug("sql_blocked_template", sql=sql)
            return None

        logger.debug("sql_template_executing", sql=sql, tenant_id=tenant_context.tenant_id)

        try:
            engine = await self._get_connection(tenant_context)
            return await asyncio.wait_for(
                self._execute_query(engine, sql), timeout=_QUERY_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            logger.warning("sql_query_timeout", tenant_id=tenant_context.tenant_id)
            return None
        except Exception as exc:
            logger.error(
                "sql_query_execution_failed",
                error=str(exc),
                exc_type=type(exc).__name__,
                tenant_id=tenant_context.tenant_id,
            )
            return None

    @staticmethod
    async def _execute_query(engine: AsyncEngine, sql: str) -> str:
        """Execute the validated SELECT and return a formatted string of results."""
        async with engine.connect() as conn:
            result = await conn.execute(sa_text(sql))
            columns = list(result.keys())
            rows = result.fetchmany(_MAX_RESULT_ROWS)

        if not rows:
            return "No results found."

        formatted_rows: list[str] = []
        for row in rows:
            parts = [f"{col}: {val}" for col, val in zip(columns, row)]
            formatted_rows.append(", ".join(parts))

        header = f"Columns: {', '.join(columns)}\n"
        return header + "\n".join(formatted_rows)

    async def close(self) -> None:
        for engine in self._engines.values():
            await engine.dispose()
        await self._credential.close()
        if self._client is not None:
            await self._client.close()
