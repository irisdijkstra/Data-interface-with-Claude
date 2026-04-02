import asyncio
import functools
import random
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from app.utils.logging import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Coroutine[Any, Any, Any]])


def retry_async(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator that retries an async function with full-jitter exponential backoff.

    Args:
        max_attempts: Total number of attempts (including the first).
        base_delay: Starting delay in seconds before the first retry.
        max_delay: Upper bound on the computed delay.
        exceptions: Tuple of exception types that should trigger a retry.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == max_attempts:
                        break
                    # Full-jitter backoff: sleep in [0, min(max_delay, base * 2^attempt)]
                    cap = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    sleep_for = random.uniform(0, cap)
                    logger.warning(
                        "retrying_after_error",
                        func=func.__qualname__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        sleep_seconds=round(sleep_for, 2),
                        error=str(exc),
                        exc_type=type(exc).__name__,
                    )
                    await asyncio.sleep(sleep_for)
            raise last_exc  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator
