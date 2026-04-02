import json
import time
from typing import Any

from azure.data.tables.aio import TableServiceClient
from azure.identity.aio import DefaultAzureCredential
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from app.auth.azure_ad import AuthenticationError, AzureADValidator
from app.config import get_settings
from app.models.tenant import TenantConfig, TenantContext
from app.utils.logging import get_logger

logger = get_logger(__name__)

_TENANT_CACHE_TTL = 300  # 5-minute in-process cache

_SKIP_PATHS = frozenset(
    {"/health", "/ready", "/docs", "/openapi.json", "/redoc"}
)


class TenantRegistry:
    """Reads tenant configurations from Azure Table Storage.

    Table name : TenantRegistry
    PartitionKey: tenants
    RowKey      : {tenant_id}

    Columns: search_index_name, key_vault_uri, display_name,
             allowed_sql_tables (JSON array string), is_active (bool)
    """

    def __init__(self, storage_account_name: str) -> None:
        self._endpoint = (
            f"https://{storage_account_name}.table.core.windows.net"
        )
        self._credential = DefaultAzureCredential()
        self._cache: dict[str, tuple[TenantConfig | None, float]] = {}

    async def get_tenant(self, tenant_id: str) -> TenantConfig | None:
        """Return TenantConfig for *tenant_id*, or None if not registered.

        Results are cached for 5 minutes to reduce Table Storage round-trips.
        """
        entry = self._cache.get(tenant_id)
        if entry is not None:
            config, expires_at = entry
            if time.monotonic() < expires_at:
                return config

        config = await self._fetch_tenant(tenant_id)
        self._cache[tenant_id] = (config, time.monotonic() + _TENANT_CACHE_TTL)
        return config

    async def _fetch_tenant(self, tenant_id: str) -> TenantConfig | None:
        try:
            async with TableServiceClient(
                endpoint=self._endpoint, credential=self._credential
            ) as service:
                table_client = service.get_table_client("TenantRegistry")
                entity: dict[str, Any] = await table_client.get_entity(
                    partition_key="tenants", row_key=tenant_id
                )

            allowed_sql_tables: list[str] = json.loads(
                entity.get("allowed_sql_tables", "[]")
            )
            return TenantConfig(
                tenant_id=tenant_id,
                display_name=entity.get("display_name", ""),
                search_index_name=entity["search_index_name"],
                key_vault_uri=entity["key_vault_uri"],
                allowed_sql_tables=allowed_sql_tables,
                is_active=bool(entity.get("is_active", True)),
            )
        except Exception as exc:
            # ResourceNotFoundError or similar — treat as unknown tenant
            logger.warning(
                "tenant_registry_lookup_failed",
                tenant_id=tenant_id,
                error=str(exc),
            )
            return None

    async def close(self) -> None:
        await self._credential.close()


class TenantContextMiddleware(BaseHTTPMiddleware):
    """Starlette middleware that authenticates every request and populates
    request.state.tenant (TenantContext) and request.state.user (TokenClaims).

    Skips authentication for /health, /ready, /docs, /openapi.json, /redoc.
    """

    def __init__(self, app: ASGIApp, registry: TenantRegistry) -> None:
        super().__init__(app)
        settings = get_settings()
        self._validator = AzureADValidator(
            tenant_id=settings.AZURE_TENANT_ID,
            audience=settings.AZURE_CLIENT_ID,
        )
        self._registry = registry

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if request.url.path in _SKIP_PATHS:
            return await call_next(request)

        # Extract Bearer token
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return _problem(401, "Missing or malformed Authorization header")

        token = auth_header[len("Bearer "):]

        # Validate JWT — tenant_id comes only from the token, never from request
        try:
            claims = await self._validator.validate_token(token)
        except AuthenticationError as exc:
            return _problem(401, exc.detail)
        except Exception as exc:
            logger.exception("unexpected_token_validation_error", error=str(exc))
            return _problem(401, "Token validation failed")

        # Look up tenant in registry
        tenant_config = await self._registry.get_tenant(claims.tenant_id)
        if tenant_config is None:
            logger.warning(
                "unknown_tenant",
                tenant_id=claims.tenant_id,
                user_id_hash=claims.user_id[:8],
            )
            return _problem(403, "Tenant not registered")

        if not tenant_config.is_active:
            logger.warning("inactive_tenant", tenant_id=claims.tenant_id)
            return _problem(403, "Tenant account is not active")

        request.state.user = claims
        request.state.tenant = TenantContext(
            tenant_id=tenant_config.tenant_id,
            display_name=tenant_config.display_name,
            search_index_name=tenant_config.search_index_name,
            key_vault_uri=tenant_config.key_vault_uri,
            allowed_sql_tables=tenant_config.allowed_sql_tables,
        )

        return await call_next(request)


def _problem(status: int, detail: str) -> JSONResponse:
    """Return an RFC 7807 Problem Details response."""
    return JSONResponse(
        status_code=status,
        content={"type": "about:blank", "status": status, "detail": detail},
    )
