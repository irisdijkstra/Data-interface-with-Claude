"""EmbeddingService — Azure OpenAI text-embedding-3-large via private endpoint.

Security invariants:
- Client constructed with DefaultAzureCredential (no API key in code or env).
- Text content and embedding vectors are NEVER logged.
- Endpoint comes from Settings only; no public fallback.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from azure.identity.aio import DefaultAzureCredential
from openai import AsyncAzureOpenAI, RateLimitError, APIStatusError
from openai._exceptions import APITimeoutError

from app.utils.logging import get_logger
from app.utils.retry import retry_async

if TYPE_CHECKING:
    from app.config import Settings

logger = get_logger(__name__)

_BATCH_SIZE = 16
_EMBEDDING_DIMENSIONS = 3072  # text-embedding-3-large output dims


class EmbeddingService:
    """Async wrapper around Azure OpenAI embeddings endpoint."""

    def __init__(self, settings: "Settings") -> None:
        self._settings = settings
        # DefaultAzureCredential covers Managed Identity, CLI, env-based SP, etc.
        # The credential is async — it is reused across the service's lifetime.
        self._credential = DefaultAzureCredential()
        self._client: AsyncAzureOpenAI | None = None

    async def _get_client(self) -> AsyncAzureOpenAI:
        """Return (or lazily initialise) the AsyncAzureOpenAI client.

        The client is initialised once; token refresh is handled inside the SDK.
        """
        if self._client is None:
            # Fetch an initial token so we can pass it; the SDK's built-in
            # azure_ad_token_provider pattern handles subsequent refreshes.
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

    @retry_async(
        max_attempts=4,
        base_delay=1.0,
        max_delay=30.0,
        exceptions=(RateLimitError, APITimeoutError, APIStatusError),
    )
    async def embed(self, text: str) -> list[float]:
        """Embed a single piece of text.

        Returns a 3072-dimensional float vector.
        Text content is never logged.
        """
        client = await self._get_client()
        response = await client.embeddings.create(
            model=self._settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            input=text,
            dimensions=_EMBEDDING_DIMENSIONS,
        )
        vector: list[float] = response.data[0].embedding
        logger.debug(
            "embed_single_complete",
            deployment=self._settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            vector_len=len(vector),
            # text and vector values intentionally omitted
        )
        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in batches of 16.

        Processes batches sequentially to respect rate limits.
        Returns a list of float vectors in the same order as the input.
        Text content is never logged.
        """
        results: list[list[float]] = []
        for batch_start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[batch_start : batch_start + _BATCH_SIZE]
            batch_vectors = await self._embed_batch_chunk(batch)
            results.extend(batch_vectors)
            logger.debug(
                "embed_batch_chunk_complete",
                batch_start=batch_start,
                batch_size=len(batch),
                total=len(texts),
            )
        return results

    @retry_async(
        max_attempts=4,
        base_delay=1.0,
        max_delay=30.0,
        exceptions=(RateLimitError, APITimeoutError, APIStatusError),
    )
    async def _embed_batch_chunk(self, texts: list[str]) -> list[list[float]]:
        """Send one batch of up to 16 texts to the embeddings endpoint."""
        client = await self._get_client()
        response = await client.embeddings.create(
            model=self._settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            input=texts,
            dimensions=_EMBEDDING_DIMENSIONS,
        )
        # SDK returns items sorted by index; preserve that ordering.
        sorted_data = sorted(response.data, key=lambda d: d.index)
        return [item.embedding for item in sorted_data]

    async def close(self) -> None:
        """Release credential resources; call during application shutdown."""
        await self._credential.close()
        if self._client is not None:
            await self._client.close()
