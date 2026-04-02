"""SqlConnector — extracts table schemas (not data) from tenant SQL databases.

Security invariants:
- Only tables listed in TenantContext.allowed_sql_tables are inspected.
- PII columns are excluded using a column-name pattern list.
- Sample rows are limited to 3 per table.
- No raw data values appear in source_url.
- Connection string comes from the tenant's Key Vault.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from sqlalchemy import inspect, text as sa_text
from sqlalchemy.ext.asyncio import create_async_engine

from app.utils import keyvault
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from app.models.tenant import TenantContext

logger = get_logger(__name__)

_SQL_SECRET_NAME = "sql-connection-string"
_MAX_SAMPLE_ROWS = 3

# Column name patterns that indicate PII — matched case-insensitively
_PII_COLUMN_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(email|e_?mail)\b", re.IGNORECASE),
    re.compile(r"\b(password|passwd|wachtwoord)\b", re.IGNORECASE),
    re.compile(r"\b(ssn|social_?security)\b", re.IGNORECASE),
    re.compile(r"\b(bsn|burgerservicenummer)\b", re.IGNORECASE),
    re.compile(r"\b(phone|telefoon|mobile|mobiel)\b", re.IGNORECASE),
    re.compile(r"\b(ip_?address|ip_?addr)\b", re.IGNORECASE),
    re.compile(r"\b(dob|date_?of_?birth|geboortedatum)\b", re.IGNORECASE),
    re.compile(r"\b(credit_?card|card_?number|cvv|cvc)\b", re.IGNORECASE),
    re.compile(r"\b(iban|bank_?account)\b", re.IGNORECASE),
]


def _is_pii_column(column_name: str) -> bool:
    return any(p.search(column_name) for p in _PII_COLUMN_PATTERNS)


class SqlConnector:
    """Extracts schema descriptions (with sanitised samples) from tenant databases."""

    def __init__(self, tenant_context: "TenantContext") -> None:
        self._tenant_context = tenant_context
        self._engine = None

    async def _get_engine(self):
        if self._engine is None:
            conn_str = await keyvault.get_secret(
                self._tenant_context.key_vault_uri,
                _SQL_SECRET_NAME,
            )
            self._engine = create_async_engine(
                conn_str,
                pool_pre_ping=True,
                pool_size=1,
                max_overflow=0,
            )
        return self._engine

    async def extract_schema(self) -> list[tuple[str, str]]:
        """Return a list of (table_name, schema_text) for allowed tables.

        schema_text format:
            Table: {name}
            Columns: {col} ({type}), {col} ({type}), ...
            Sample rows: row1 | row2 | row3
        """
        engine = await self._get_engine()
        results: list[tuple[str, str]] = []

        for table_name in self._tenant_context.allowed_sql_tables:
            try:
                schema_text = await self._describe_table(engine, table_name)
                results.append((table_name, schema_text))
                logger.debug(
                    "schema_extracted",
                    table=table_name,
                    tenant_id=self._tenant_context.tenant_id,
                )
            except Exception as exc:
                logger.warning(
                    "schema_extraction_failed",
                    table=table_name,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                    tenant_id=self._tenant_context.tenant_id,
                )

        return results

    @staticmethod
    async def _describe_table(engine, table_name: str) -> str:
        """Build a human-readable schema description for *table_name*."""
        async with engine.connect() as conn:
            # Use sync inspection via run_sync for metadata operations
            insp = await conn.run_sync(lambda sync_conn: inspect(sync_conn))
            columns = insp.get_columns(table_name)

        # Filter PII columns
        safe_columns = [col for col in columns if not _is_pii_column(col["name"])]
        col_descriptions = ", ".join(
            f"{col['name']} ({col['type']})" for col in safe_columns
        )
        safe_col_names = [col["name"] for col in safe_columns]

        # Fetch sample rows (safe columns only)
        sample_rows_text = ""
        if safe_col_names:
            cols_sql = ", ".join(f'"{c}"' for c in safe_col_names)
            sample_sql = f'SELECT {cols_sql} FROM "{table_name}" LIMIT {_MAX_SAMPLE_ROWS}'
            async with engine.connect() as conn:
                result = await conn.execute(sa_text(sample_sql))
                rows = result.fetchall()

            row_strings = []
            for row in rows:
                parts = [f"{col}: {val}" for col, val in zip(safe_col_names, row)]
                row_strings.append(", ".join(parts))

            if row_strings:
                sample_rows_text = "\nSample rows: " + " | ".join(row_strings)

        return (
            f"Table: {table_name}\n"
            f"Columns: {col_descriptions}"
            f"{sample_rows_text}"
        )

    @staticmethod
    def make_source_url(table_name: str) -> str:
        return f"sql://{table_name}"

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
