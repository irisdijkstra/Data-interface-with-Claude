from pydantic import BaseModel


class TenantConfig(BaseModel):
    tenant_id: str
    display_name: str
    search_index_name: str
    key_vault_uri: str
    allowed_sql_tables: list[str]
    is_active: bool = True


class TenantContext(BaseModel):
    """Runtime context attached to request.state for the duration of a request."""

    tenant_id: str
    display_name: str
    search_index_name: str
    key_vault_uri: str
    allowed_sql_tables: list[str]
