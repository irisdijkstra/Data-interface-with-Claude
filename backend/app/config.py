from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Azure AD
    AZURE_TENANT_ID: str
    AZURE_CLIENT_ID: str  # backend app registration audience

    # Key Vault
    AZURE_KEYVAULT_URI: str  # shared Key Vault for tenant registry

    # Azure OpenAI (private endpoint — no public internet)
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str
    AZURE_OPENAI_CHAT_DEPLOYMENT: str

    # Azure AI Search (private endpoint)
    AZURE_SEARCH_ENDPOINT: str

    # Azure Table Storage (tenant registry)
    AZURE_STORAGE_ACCOUNT_NAME: str = ""

    # CORS — comma-separated list of allowed origins
    ALLOWED_ORIGINS: str = ""

    # Behaviour limits
    MAX_QUERY_LENGTH: int = Field(default=2000, ge=1, le=32_000)
    MAX_HISTORY_TURNS: int = Field(default=5, ge=1, le=20)
    RATE_LIMIT_PER_MINUTE: int = Field(default=20, ge=1, le=1000)

    # Observability
    LOG_LEVEL: str = "INFO"
    APPLICATIONINSIGHTS_CONNECTION_STRING: str = ""

    # Runtime
    ENVIRONMENT: str = "dev"  # dev | staging | prod
    VERSION: str = "0.1.0"

    @property
    def allowed_origins_list(self) -> list[str]:
        if not self.ALLOWED_ORIGINS:
            return []
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "prod"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
