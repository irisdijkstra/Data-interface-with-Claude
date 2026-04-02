import hashlib
import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, WrappedLogger

from app.config import get_settings


def _drop_color_message_key(
    logger: WrappedLogger, method_name: str, event_dict: EventDict
) -> EventDict:
    """Remove uvicorn's color_message key to avoid duplication."""
    event_dict.pop("color_message", None)
    return event_dict


def _redact_sensitive_fields(
    logger: WrappedLogger, method_name: str, event_dict: EventDict
) -> EventDict:
    """
    Strip or replace fields that must never appear in logs.
    - embedding vectors are removed entirely (too large and sensitive)
    - raw SQL parameter values are replaced with [REDACTED]
    - user query content is [REDACTED] at INFO+, present only at DEBUG
    """
    settings = get_settings()

    # Never log embedding vectors
    event_dict.pop("embedding_vector", None)
    event_dict.pop("content_vector", None)

    # Never log raw SQL bind values
    if "sql_params" in event_dict:
        event_dict["sql_params"] = "[REDACTED]"

    # At INFO and above, redact user query content
    level = method_name.upper()
    if level not in ("DEBUG", "NOTSET") and not settings.LOG_LEVEL.upper() == "DEBUG":
        if "query" in event_dict:
            event_dict["query"] = "[REDACTED]"
        if "user_message" in event_dict:
            event_dict["user_message"] = "[REDACTED]"

    return event_dict


def configure_logging() -> None:
    settings = get_settings()

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        _drop_color_message_key,
        _redact_sensitive_fields,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
    ]

    if settings.is_production or settings.ENVIRONMENT == "staging":
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors
        + [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(settings.LOG_LEVEL.upper())

    # Suppress noisy third-party loggers in production
    for noisy in ("azure.core.pipeline", "azure.identity", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def bind_request_context(tenant_id: str, user_id: str, trace_id: str) -> None:
    """Bind per-request fields to structlog contextvars.

    user_id is SHA-256 hashed before binding so raw OIDs never appear in logs.
    """
    user_id_hash = hashlib.sha256(user_id.encode()).hexdigest()[:16]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        tenant_id=tenant_id,
        user_id_hash=user_id_hash,
        trace_id=trace_id,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
