import traceback
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app.auth.tenant_context import TenantContextMiddleware, TenantRegistry
from app.config import get_settings
from app.routers import chat, health, history, ingest
from app.utils.keyvault import close_keyvault_client, get_secret
from app.utils.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager.

    Startup:
    - Configures structured logging.
    - Warms the Key Vault client by fetching a canary secret (proves Managed
      Identity is working and the vault is reachable before the first request).
    - Pre-populates the AzureADValidator JWKS cache so the first request does
      not pay the JWKS fetch latency.

    Shutdown:
    - Closes the Key Vault credential cleanly.
    """
    configure_logging()
    logger = get_logger(__name__)
    settings = get_settings()

    logger.info(
        "application_starting",
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
    )

    # Warm Key Vault — a failure here is fatal (no secrets = no operation)
    try:
        await get_secret(settings.AZURE_KEYVAULT_URI, "canary")
    except Exception as exc:
        # canary secret may not exist — what matters is the vault is reachable
        if "ResourceNotFound" not in type(exc).__name__:
            logger.error("keyvault_warmup_failed", error=str(exc))
            raise

    # Warm JWKS cache for the configured tenant
    try:
        from app.auth.azure_ad import AzureADValidator  # noqa: PLC0415

        validator = AzureADValidator(
            tenant_id=settings.AZURE_TENANT_ID,
            audience=settings.AZURE_CLIENT_ID,
        )
        await validator._fetch_jwks()
        app.state.validator = validator
    except Exception as exc:
        logger.warning("jwks_warmup_failed", error=str(exc))

    # Setup OpenTelemetry / Azure Monitor if connection string is configured
    if settings.APPLICATIONINSIGHTS_CONNECTION_STRING:
        _configure_azure_monitor(settings.APPLICATIONINSIGHTS_CONNECTION_STRING)

    logger.info("application_started")
    yield

    # Graceful shutdown
    logger.info("application_shutting_down")
    await close_keyvault_client()
    logger.info("application_stopped")


def _configure_azure_monitor(connection_string: str) -> None:
    """Wire up OpenTelemetry with Azure Monitor exporter."""
    try:
        from azure.monitor.opentelemetry import configure_azure_monitor  # noqa: PLC0415

        configure_azure_monitor(connection_string=connection_string)
    except ImportError:
        get_logger(__name__).warning(
            "azure_monitor_sdk_not_installed",
            hint="pip install azure-monitor-opentelemetry",
        )


def _problem_response(status_code: int, detail: str) -> JSONResponse:
    """RFC 7807 Problem Details response — never exposes raw tracebacks."""
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "about:blank",
            "status": status_code,
            "detail": detail,
        },
    )


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="DataBot RAG API",
        version=settings.VERSION,
        # Disable automatic /docs in production to reduce attack surface
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
        openapi_url=None if settings.is_production else "/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------
    limiter = Limiter(key_func=get_remote_address, default_limits=[])
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)

    # ------------------------------------------------------------------
    # CORS — explicit origins only, never wildcard
    # ------------------------------------------------------------------
    allowed_origins = settings.allowed_origins_list
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Trace-Id"],
        )

    # ------------------------------------------------------------------
    # Tenant context + JWT authentication middleware
    # ------------------------------------------------------------------
    registry = TenantRegistry(
        storage_account_name=settings.AZURE_STORAGE_ACCOUNT_NAME
    )
    app.add_middleware(TenantContextMiddleware, registry=registry)

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(history.router)
    app.include_router(ingest.router)

    # ------------------------------------------------------------------
    # Global exception handlers (RFC 7807 — no raw tracebacks to clients)
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger = get_logger(__name__)
        logger.exception(
            "unhandled_exception",
            path=request.url.path,
            method=request.method,
            error=str(exc),
        )
        return _problem_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "An unexpected error occurred. Please try again later.",
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request, exc: ValueError
    ) -> JSONResponse:
        return _problem_response(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))

    return app


app = create_app()
