from fastapi import Depends, HTTPException, Request

from app.auth.azure_ad import TokenClaims
from app.config import Settings, get_settings
from app.models.tenant import TenantContext


def get_settings_dep() -> Settings:
    return get_settings()


def get_tenant_context(request: Request) -> TenantContext:
    """Return the TenantContext attached by TenantContextMiddleware.

    Raises HTTP 401 if the middleware did not populate request.state.tenant,
    which should never happen on authenticated routes but is guarded explicitly.
    """
    tenant: TenantContext | None = getattr(request.state, "tenant", None)
    if tenant is None:
        raise HTTPException(status_code=401, detail="Tenant context not available")
    return tenant


def get_current_user(request: Request) -> TokenClaims:
    """Return the TokenClaims attached by TenantContextMiddleware.

    Raises HTTP 401 if the middleware did not populate request.state.user.
    """
    user: TokenClaims | None = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


def require_admin_role(
    user: TokenClaims = Depends(get_current_user),
) -> TokenClaims:
    """Verify the caller holds the DataBot.Admin application role.

    Raises HTTP 403 if the role is absent.
    """
    if "DataBot.Admin" not in user.roles:
        raise HTTPException(
            status_code=403,
            detail="The DataBot.Admin role is required for this operation",
        )
    return user
