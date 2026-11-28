from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    secret_key: str = "dev-only-change-this-secret"
    database_url: str = "sqlite:///./clarifai.db"
    access_token_minutes: int = 720
    frontend_origin: str = "http://localhost:5173"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    ambiguity_provider: str = "auto"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    ambiguity_llm_timeout_seconds: int = 45
    redis_url: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_use_tls: bool = True
    public_backend_url: str = "http://127.0.0.1:8000"
    email_token_minutes: int = 30
    require_email_verification: bool = False
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
