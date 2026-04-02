import asyncio
import time
from typing import Any

from azure.identity.aio import DefaultAzureCredential
from azure.keyvault.secrets.aio import SecretClient

from app.utils.logging import get_logger

logger = get_logger(__name__)

_SECRET_TTL_SECONDS = 300  # 5-minute in-process cache


class _CacheEntry:
    __slots__ = ("value", "expires_at")

    def __init__(self, value: str, ttl: float) -> None:
        self.value = value
        self.expires_at = time.monotonic() + ttl


class KeyVaultClient:
    """Async wrapper around azure-keyvault-secrets with per-vault caching.

    A single DefaultAzureCredential is reused across calls; it will use
    Managed Identity in Azure and environment/CLI credentials locally.
    Secrets are cached for _SECRET_TTL_SECONDS to reduce Key Vault API calls.
    Secret values are never logged.
    """

    def __init__(self) -> None:
        self._cache: dict[str, _CacheEntry] = {}
        self._lock = asyncio.Lock()
        # One credential instance covers all vaults
        self._credential = DefaultAzureCredential()

    async def get_secret(self, vault_uri: str, secret_name: str) -> str:
        cache_key = f"{vault_uri}#{secret_name}"

        # Fast path: check cache without acquiring lock
        entry = self._cache.get(cache_key)
        if entry is not None and time.monotonic() < entry.expires_at:
            return entry.value

        async with self._lock:
            # Re-check inside lock to avoid a double fetch race
            entry = self._cache.get(cache_key)
            if entry is not None and time.monotonic() < entry.expires_at:
                return entry.value

            logger.info("fetching_secret", vault_uri=vault_uri, secret_name=secret_name)
            async with SecretClient(
                vault_url=vault_uri, credential=self._credential
            ) as client:
                secret = await client.get_secret(secret_name)

            if secret.value is None:
                raise ValueError(
                    f"Secret '{secret_name}' in vault '{vault_uri}' has no value"
                )

            self._cache[cache_key] = _CacheEntry(secret.value, _SECRET_TTL_SECONDS)
            return secret.value

    async def close(self) -> None:
        await self._credential.close()


# Module-level singleton — initialised once on first import
_client: KeyVaultClient | None = None
_init_lock = asyncio.Lock()


async def _get_client() -> KeyVaultClient:
    global _client
    if _client is None:
        async with _init_lock:
            if _client is None:
                _client = KeyVaultClient()
    return _client


async def get_secret(vault_uri: str, secret_name: str) -> str:
    """Fetch a secret from Azure Key Vault, using a 5-minute in-process cache.

    Args:
        vault_uri: Full URI of the Key Vault, e.g. https://my-vault.vault.azure.net/
        secret_name: Name of the secret to retrieve.

    Returns:
        The secret value as a plain string.

    Raises:
        ValueError: If the secret exists but has no value.
        azure.core.exceptions.ResourceNotFoundError: If the secret does not exist.
    """
    client = await _get_client()
    return await client.get_secret(vault_uri, secret_name)


async def close_keyvault_client() -> None:
    """Release the underlying credential; call during application shutdown."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None
