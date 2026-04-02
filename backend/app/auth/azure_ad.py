import asyncio
import base64
import json
import time
from dataclasses import dataclass, field

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from fastapi import HTTPException

from app.utils.logging import get_logger

logger = get_logger(__name__)

_JWKS_TTL_SECONDS = 3600  # 1-hour cache for JWKS


@dataclass
class TokenClaims:
    tenant_id: str
    user_id: str   # oid claim
    email: str
    roles: list[str] = field(default_factory=list)


class AuthenticationError(HTTPException):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=401, detail=detail)


class AzureADValidator:
    """Validates Azure AD JWT tokens without trusting the algorithm header.

    Uses the cryptography library directly for RS256 signature verification to
    avoid algorithm-confusion attacks that affect some PyJWT versions.
    """

    def __init__(self, tenant_id: str, audience: str) -> None:
        self._tenant_id = tenant_id
        self._audience = audience
        self._jwks_cache: dict | None = None
        self._jwks_fetched_at: float = 0.0
        self._jwks_lock = asyncio.Lock()

    async def _fetch_jwks(self) -> dict:
        """Return the JWKS for this tenant, refreshing if the 1-hour TTL has expired."""
        async with self._jwks_lock:
            now = time.monotonic()
            if (
                self._jwks_cache is not None
                and now - self._jwks_fetched_at < _JWKS_TTL_SECONDS
            ):
                return self._jwks_cache

            url = (
                f"https://login.microsoftonline.com/"
                f"{self._tenant_id}/discovery/v2.0/keys"
            )
            logger.info("refreshing_jwks", tenant_id=self._tenant_id)
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url)
                response.raise_for_status()

            self._jwks_cache = response.json()
            self._jwks_fetched_at = now
            return self._jwks_cache

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _b64url_decode(data: str) -> bytes:
        """Base64url decode without padding."""
        padding_needed = 4 - len(data) % 4
        if padding_needed != 4:
            data += "=" * padding_needed
        return base64.urlsafe_b64decode(data)

    def _decode_header(self, token: str) -> dict:
        try:
            header_b64 = token.split(".")[0]
            return json.loads(self._b64url_decode(header_b64))
        except Exception as exc:
            raise AuthenticationError("Malformed JWT header") from exc

    def _decode_payload(self, token: str) -> dict:
        try:
            payload_b64 = token.split(".")[1]
            return json.loads(self._b64url_decode(payload_b64))
        except Exception as exc:
            raise AuthenticationError("Malformed JWT payload") from exc

    @staticmethod
    def _build_rsa_public_key(jwk: dict) -> RSAPublicKey:
        """Construct an RSA public key from a JWK dict."""
        from cryptography.hazmat.primitives.asymmetric.rsa import (
            RSAPublicNumbers,
        )

        def _b64int(val: str) -> int:
            decoded = base64.urlsafe_b64decode(val + "==")
            return int.from_bytes(decoded, "big")

        n = _b64int(jwk["n"])
        e = _b64int(jwk["e"])
        return RSAPublicNumbers(e, n).public_key()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def validate_token(self, token: str) -> TokenClaims:
        """Validate a Bearer token and return its claims.

        Steps:
        1. Decode the JWT header — extract kid and verify alg is RS256.
        2. Fetch JWKS and find the matching key by kid.
        3. Verify the RS256 signature using the cryptography library.
        4. Verify iss, aud, exp, and tid claims.
        5. Return a TokenClaims dataclass.

        Raises:
            AuthenticationError: On any validation failure.
        """
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("Invalid JWT structure")

        header = self._decode_header(token)

        if header.get("alg") != "RS256":
            raise AuthenticationError(
                f"Unsupported JWT algorithm: {header.get('alg')}"
            )

        kid = header.get("kid")
        if not kid:
            raise AuthenticationError("JWT header missing kid")

        jwks = await self._fetch_jwks()
        matching_key = next(
            (k for k in jwks.get("keys", []) if k.get("kid") == kid), None
        )
        if matching_key is None:
            # kid not found — could be a key rotation; retry once with a fresh fetch
            self._jwks_cache = None
            jwks = await self._fetch_jwks()
            matching_key = next(
                (k for k in jwks.get("keys", []) if k.get("kid") == kid), None
            )
        if matching_key is None:
            raise AuthenticationError("JWT signing key not found in JWKS")

        # Verify RS256 signature
        signing_input = f"{parts[0]}.{parts[1]}".encode()
        try:
            signature = self._b64url_decode(parts[2])
            public_key = self._build_rsa_public_key(matching_key)
            public_key.verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
        except InvalidSignature as exc:
            raise AuthenticationError("JWT signature verification failed") from exc
        except Exception as exc:
            raise AuthenticationError(
                f"JWT signature processing error: {type(exc).__name__}"
            ) from exc

        payload = self._decode_payload(token)

        # Verify expiry
        exp = payload.get("exp")
        if exp is None or time.time() > exp:
            raise AuthenticationError("JWT has expired")

        # Verify issuer — accept both v1 and v2 token issuers
        iss = payload.get("iss", "")
        valid_issuers = {
            f"https://login.microsoftonline.com/{self._tenant_id}/v2.0",
            f"https://sts.windows.net/{self._tenant_id}/",
        }
        if iss not in valid_issuers:
            raise AuthenticationError(f"JWT issuer not trusted: {iss}")

        # Verify audience
        aud = payload.get("aud", "")
        if isinstance(aud, list):
            if self._audience not in aud:
                raise AuthenticationError("JWT audience mismatch")
        elif aud != self._audience:
            raise AuthenticationError("JWT audience mismatch")

        # Extract tenant_id from tid claim — never trust a request-supplied value
        tid = payload.get("tid")
        if not tid:
            raise AuthenticationError("JWT missing tid claim")
        if tid != self._tenant_id:
            raise AuthenticationError("JWT tid does not match expected tenant")

        oid = payload.get("oid") or payload.get("sub")
        if not oid:
            raise AuthenticationError("JWT missing oid/sub claim")

        email = payload.get("preferred_username") or payload.get("email") or ""
        roles: list[str] = payload.get("roles", [])

        return TokenClaims(
            tenant_id=tid,
            user_id=oid,
            email=email,
            roles=roles,
        )
