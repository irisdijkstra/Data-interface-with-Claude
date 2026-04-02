"""Shared pytest fixtures for unit and integration tests.

No real Azure connections are made — all credentials and endpoints point to
test values that will never resolve to actual Azure resources.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.models.tenant import TenantContext
from app.services.search import SearchResult


@pytest.fixture
def settings() -> Settings:
    """Settings with test values — no real Azure connections."""
    return Settings(
        AZURE_TENANT_ID="test-tenant-00000000",
        AZURE_CLIENT_ID="test-client-id",
        AZURE_KEYVAULT_URI="https://test-kv.vault.azure.net",
        AZURE_OPENAI_ENDPOINT="https://test-openai.openai.azure.com",
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-large",
        AZURE_OPENAI_CHAT_DEPLOYMENT="gpt-4o",
        AZURE_SEARCH_ENDPOINT="https://test-search.search.windows.net",
        AZURE_STORAGE_ACCOUNT_NAME="testaccount",
        ALLOWED_ORIGINS="http://localhost:5173",
        ENVIRONMENT="test",
    )


@pytest.fixture
def tenant_context() -> TenantContext:
    """Primary test tenant — Customer A."""
    return TenantContext(
        tenant_id="customer-a-tenant-id",
        display_name="Customer A",
        search_index_name="customer-a-index",
        key_vault_uri="https://customer-a-kv.vault.azure.net",
        allowed_sql_tables=["orders", "products", "customers"],
    )


@pytest.fixture
def other_tenant_context() -> TenantContext:
    """Secondary test tenant — Customer B — for isolation tests."""
    return TenantContext(
        tenant_id="customer-b-tenant-id",
        display_name="Customer B",
        search_index_name="customer-b-index",
        key_vault_uri="https://customer-b-kv.vault.azure.net",
        allowed_sql_tables=["orders"],
    )


@pytest.fixture
def mock_search_results() -> list[SearchResult]:
    """Realistic search results all belonging to customer-a."""
    return [
        SearchResult(
            index=1,
            score=3.85,
            content="Q3 2024 revenue was €12.5 million, up 18% year-on-year.",
            source_url="blob://reports/q3-2024-financials.pdf",
            doc_title="Q3 2024 Financial Report",
            source_type="blob",
            page_num=4,
        ),
        SearchResult(
            index=2,
            score=3.72,
            content="Total orders processed in Q3: 45,230. Average order value: €276.",
            source_url="sql://orders",
            doc_title="Schema: orders",
            source_type="sql",
            page_num=None,
        ),
        SearchResult(
            index=3,
            score=3.61,
            content="Customer satisfaction score reached 87% based on post-delivery surveys.",
            source_url="sharepoint://https://contoso.sharepoint.com/sites/data/Shared%20Documents/customer-sat-q3.docx",
            doc_title="Customer Satisfaction Report Q3 2024",
            source_type="sharepoint",
            page_num=2,
        ),
    ]


@pytest.fixture
def app():
    """FastAPI application instance configured for testing.

    Authentication middleware is bypassed by overriding dependencies.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi import Request

    from app.main import create_app
    from app.auth.azure_ad import TokenClaims
    from app.models.tenant import TenantContext as TC
    from app.dependencies import get_tenant_context, get_current_user

    test_app = create_app()

    test_tenant = TC(
        tenant_id="customer-a-tenant-id",
        display_name="Customer A",
        search_index_name="customer-a-index",
        key_vault_uri="https://customer-a-kv.vault.azure.net",
        allowed_sql_tables=["orders", "products", "customers"],
    )
    test_claims = TokenClaims(
        tenant_id="customer-a-tenant-id",
        user_id="test-user-oid-12345",
        email="testuser@customer-a.com",
        roles=["DataBot.User"],
    )

    def _override_tenant(request: Request) -> TC:
        return test_tenant

    def _override_user(request: Request) -> TokenClaims:
        return test_claims

    test_app.dependency_overrides[get_tenant_context] = _override_tenant
    test_app.dependency_overrides[get_current_user] = _override_user

    return test_app


@pytest_asyncio.fixture
async def async_client(app) -> AsyncClient:
    """httpx AsyncClient wired against the FastAPI app."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client
