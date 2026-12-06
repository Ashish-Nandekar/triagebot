"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with defaults."""

    # Application
    environment: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Database
    database_url: str = "postgresql://triagebot:triagebot_password@localhost:5432/triagebot"

    # GitHub App
    github_app_id: str = ""
    github_app_private_key: str = ""
    github_webhook_secret: str = ""

    # ML Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    label_auto_apply_threshold: float = 0.85
    label_suggest_threshold: float = 0.60
    duplicate_similarity_threshold: float = 0.80

    # Optional: LLM provider
    llm_provider_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "gpt-3.5-turbo"

    # Optional: Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama2"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


settings = Settings()
