"""Unit tests for JWT authentication and tenant context middleware.

Tests validate:
- Token signature, expiry, audience, issuer verification.
- tenant_id comes exclusively from the 'tid' claim.
- Inactive tenants return 403.
- Missing tokens return 401.
"""

from __future__ import annotations

import base64
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from app.auth.azure_ad import AuthenticationError, AzureADValidator, TokenClaims


# ---------------------------------------------------------------------------
# Helpers — build real RS256 JWTs for testing
# ---------------------------------------------------------------------------

def _generate_rsa_key_pair():
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    return private_key, private_key.public_key()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _int_to_b64url(n: int) -> str:
    length = (n.bit_length() + 7) // 8
    return _b64url_encode(n.to_bytes(length, "big"))


def _build_jwks(public_key, kid: str = "test-key-id") -> dict:
    pub_numbers = public_key.public_numbers()
    return {
        "keys": [
            {
                "kty": "RSA",
                "kid": kid,
                "alg": "RS256",
                "use": "sig",
                "n": _int_to_b64url(pub_numbers.n),
                "e": _int_to_b64url(pub_numbers.e),
            }
        ]
    }


def _sign_jwt(
    private_key,
    payload: dict,
    kid: str = "test-key-id",
    algorithm: str = "RS256",
) -> str:
    header = {"alg": algorithm, "typ": "JWT", "kid": kid}
    header_b64 = _b64url_encode(json.dumps(header).encode())
    payload_b64 = _b64url_encode(json.dumps(payload).encode())
    signing_input = f"{header_b64}.{payload_b64}".encode()

    signature = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    sig_b64 = _b64url_encode(signature)
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def _make_valid_payload(
    tenant_id: str = "test-tenant-00000000",
    audience: str = "test-client-id",
    exp_offset: int = 3600,
) -> dict:
    now = int(time.time())
    return {
        "iss": f"https://login.microsoftonline.com/{tenant_id}/v2.0",
        "aud": audience,
        "tid": tenant_id,
        "oid": "user-oid-12345678",
        "preferred_username": "alice@contoso.com",
        "exp": now + exp_offset,
        "iat": now - 5,
        "nbf": now - 5,
        "roles": ["DataBot.User"],
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rsa_key_pair():
    return _generate_rsa_key_pair()


@pytest.fixture
def validator():
    return AzureADValidator(
        tenant_id="test-tenant-00000000",
        audience="test-client-id",
    )


@pytest.fixture
def patched_jwks(rsa_key_pair):
    """Patch _fetch_jwks to return the test JWKS without HTTP calls."""
    _, public_key = rsa_key_pair
    jwks = _build_jwks(public_key)

    async def _mock_fetch_jwks(self):
        self._jwks_cache = jwks
        self._jwks_fetched_at = time.monotonic()
        return jwks

    return _mock_fetch_jwks, jwks


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_validate_valid_token(rsa_key_pair, validator, patched_jwks):
    """A correctly signed, unexpired token should return TokenClaims."""
    private_key, _ = rsa_key_pair
    mock_fetch, _ = patched_jwks
    payload = _make_valid_payload()
    token = _sign_jwt(private_key, payload)

    with patch.object(AzureADValidator, "_fetch_jwks", mock_fetch):
        claims = await validator.validate_token(token)

    assert isinstance(claims, TokenClaims)
    assert claims.tenant_id == "test-tenant-00000000"
    assert claims.user_id == "user-oid-12345678"
    assert claims.email == "alice@contoso.com"
    assert "DataBot.User" in claims.roles


@pytest.mark.asyncio
async def test_validate_expired_token(rsa_key_pair, validator, patched_jwks):
    """An expired token should raise AuthenticationError."""
    private_key, _ = rsa_key_pair
    mock_fetch, _ = patched_jwks
    payload = _make_valid_payload(exp_offset=-3600)  # expired 1 hour ago
    token = _sign_jwt(private_key, payload)

    with patch.object(AzureADValidator, "_fetch_jwks", mock_fetch):
        with pytest.raises(AuthenticationError) as exc_info:
            await validator.validate_token(token)

    assert "expired" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_validate_wrong_audience(rsa_key_pair, validator, patched_jwks):
    """A token with a different audience should raise AuthenticationError."""
    private_key, _ = rsa_key_pair
    mock_fetch, _ = patched_jwks
    payload = _make_valid_payload(audience="wrong-client-id")
    token = _sign_jwt(private_key, payload)

    with patch.object(AzureADValidator, "_fetch_jwks", mock_fetch):
        with pytest.raises(AuthenticationError) as exc_info:
            await validator.validate_token(token)

    assert "audience" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_validate_wrong_issuer(rsa_key_pair, validator, patched_jwks):
    """A token with a non-trusted issuer should raise AuthenticationError."""
    private_key, _ = rsa_key_pair
    mock_fetch, _ = patched_jwks
    payload = _make_valid_payload()
    payload["iss"] = "https://evil.example.com/"
    token = _sign_jwt(private_key, payload)

    with patch.object(AzureADValidator, "_fetch_jwks", mock_fetch):
        with pytest.raises(AuthenticationError) as exc_info:
            await validator.validate_token(token)

    assert "issuer" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_tenant_id_comes_from_tid_claim(rsa_key_pair, patched_jwks):
    """TokenClaims.tenant_id must equal the 'tid' claim — not the iss or anything else."""
    private_key, _ = rsa_key_pair
    mock_fetch, _ = patched_jwks
    expected_tid = "test-tenant-00000000"

    validator = AzureADValidator(tenant_id=expected_tid, audience="test-client-id")
    payload = _make_valid_payload(tenant_id=expected_tid)
    # Ensure iss tenant matches so issuer check passes
    token = _sign_jwt(private_key, payload)

    with patch.object(AzureADValidator, "_fetch_jwks", mock_fetch):
        claims = await validator.validate_token(token)

    # The claims.tenant_id must be the raw 'tid' value from the JWT
    assert claims.tenant_id == payload["tid"]
    assert claims.tenant_id == expected_tid


@pytest.mark.asyncio
async def test_inactive_tenant_returns_403():
    """When TenantRegistry returns is_active=False, middleware should return 403."""
    from starlette.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from app.auth.tenant_context import TenantContextMiddleware, TenantRegistry
    from app.models.tenant import TenantConfig

    async def dummy_endpoint(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    inner_app = Starlette(routes=[Route("/api/v1/chat", dummy_endpoint, methods=["POST"])])

    mock_registry = AsyncMock(spec=TenantRegistry)
    mock_registry.get_tenant.return_value = TenantConfig(
        tenant_id="test-tenant-00000000",
        display_name="Inactive Corp",
        search_index_name="inactive-index",
        key_vault_uri="https://inactive-kv.vault.azure.net",
        allowed_sql_tables=[],
        is_active=False,
    )

    private_key, public_key = _generate_rsa_key_pair()
    jwks = _build_jwks(public_key)

    async def _mock_fetch_jwks(self):
        self._jwks_cache = jwks
        self._jwks_fetched_at = time.monotonic()
        return jwks

    # Patch __init__ to avoid needing real settings
    with patch("app.auth.tenant_context.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            AZURE_TENANT_ID="test-tenant-00000000",
            AZURE_CLIENT_ID="test-client-id",
        )
        middleware_app = TenantContextMiddleware(inner_app, registry=mock_registry)

    payload = _make_valid_payload()
    token = _sign_jwt(private_key, payload)

    with patch.object(AzureADValidator, "_fetch_jwks", _mock_fetch_jwks):
        from starlette.testclient import TestClient

        client = TestClient(middleware_app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/chat",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 403
    assert "active" in response.json().get("detail", "").lower()


@pytest.mark.asyncio
async def test_missing_token_returns_401():
    """A request without an Authorization header should return 401."""
    from starlette.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from app.auth.tenant_context import TenantContextMiddleware, TenantRegistry

    async def dummy_endpoint(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    inner_app = Starlette(routes=[Route("/api/v1/chat", dummy_endpoint, methods=["POST"])])
    mock_registry = AsyncMock(spec=TenantRegistry)

    with patch("app.auth.tenant_context.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            AZURE_TENANT_ID="test-tenant-00000000",
            AZURE_CLIENT_ID="test-client-id",
        )
        middleware_app = TenantContextMiddleware(inner_app, registry=mock_registry)

    client = TestClient(middleware_app, raise_server_exceptions=False)
    response = client.post("/api/v1/chat")  # no Authorization header

    assert response.status_code == 401
    assert "Authorization" in response.json().get("detail", "")
