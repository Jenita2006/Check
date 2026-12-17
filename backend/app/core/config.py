from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "SatyaCheck"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"

    # Offline enforcement: no network calls at runtime
    offline_mode: bool = True

    # Storage paths
    base_dir: Path = Path(__file__).resolve().parents[3]
    data_dir: Path = Path(__file__).resolve().parents[3] / "data"
    models_dir: Path = Path(__file__).resolve().parents[3] / "models"
    db_path: Path = Path(__file__).resolve().parents[3] / "data" / "satyacheck.db"

    # Pinned model identifiers (verified on Hugging Face model cards)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    span_model: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
    llm_repo: str = "unsloth/Qwen3.5-4B-GGUF"
    llm_filename: str = "Qwen3.5-4B-Q4_K_M.gguf"

    # Limits
    max_response_chars: int = 50_000
    max_upload_bytes: int = 25 * 1024 * 1024  # 25 MB


settings = Settings()
