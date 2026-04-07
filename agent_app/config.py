from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_URL = f"sqlite:///{(BASE_DIR / 'ferrey_agent.db').as_posix()}"
ENV_PATH = BASE_DIR / ".env"
ENV_EXAMPLE_PATH = BASE_DIR / ".env.example"
ENV_DIR = BASE_DIR / "envs"
ENV_DIR_PATH = ENV_DIR / ".env"
ENV_DIR_EXAMPLE_PATH = ENV_DIR / ".env.example"

for candidate in (ENV_EXAMPLE_PATH, ENV_DIR_EXAMPLE_PATH):
    if candidate.exists():
        load_dotenv(candidate, override=False)
for candidate in (ENV_PATH, ENV_DIR_PATH):
    if candidate.exists():
        load_dotenv(candidate, override=True)


class Settings(BaseSettings):
    database_url: str = DEFAULT_SQLITE_URL
    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    app_name: str = "Ferreycorp AI Agent"
    app_env: str = "development"
    model_version: str = "xgboost_v2"
    auth_mode: str = "jwt"
    jwt_secret: str = "change-this-secret-to-a-32-char-plus-key"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    default_preview_limit: int = 20
    session_memory_turns: int = 6
    export_dir: str = "exports"
    allow_rule_based_fallback: bool = True
    budget_guardrails_enabled: bool = True
    session_query_limit: int = 12
    max_user_message_chars: int = 320
    openai_max_output_tokens: int = 220
    openai_max_tool_calls: int = 2
    budget_notice: str = (
        "Demo con presupuesto limitado de OpenAI. "
        "Usa preguntas cortas, especificas y orientadas al caso Ferreycorp."
    )
    demo_access_code: str = ""
    demo_access_role: str = "admin"
    demo_access_enabled: bool = True
    gcp_project_id: str = ""
    gcs_bucket: str = ""
    scored_data_uri: str = ""
    model_metrics_uri: str = ""
    model_artifact_uri: str = ""
    threshold_uri: str = ""
    export_storage_mode: str = "local"
    exports_prefix: str = "exports"
    export_signed_url_minutes: int = 30

    model_config = SettingsConfigDict(
        env_file=tuple(
            str(path)
            for path in (ENV_EXAMPLE_PATH, ENV_DIR_EXAMPLE_PATH, ENV_PATH, ENV_DIR_PATH)
            if path.exists()
        ),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def export_path(self) -> Path:
        path = BASE_DIR / self.export_dir
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
