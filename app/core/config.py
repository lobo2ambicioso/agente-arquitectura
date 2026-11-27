"""Configuración de la aplicación leída desde variables de entorno / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parámetros de configuración. Todos tienen valor por defecto seguro (sin secretos)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "agente-arquitectura"
    log_level: str = "INFO"

    # LLM
    llm_provider: Literal["api", "ollama"] = "api"
    llm_api_key: SecretStr | None = None
    llm_model: str = ""
    ollama_url: str = "http://ollama:11434"

    # RAG
    embeddings_model: str = ""
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "arquitectura"
    rag_top_k: int = 5
    corpus_dir: Path = Path("corpus")

    # Few-shot y trazas
    fewshot_bank_dir: Path = Path("app/modules/fewshot/bank")
    traces_path: Path = Path("traces/trazas.jsonl")

    # Canal (usados por n8n / Caddy, no por la API directamente)
    n8n_host: str = ""
    telegram_bot_token: SecretStr | None = None
    domain: str = ""


@lru_cache
def get_settings() -> Settings:
    """Devuelve una instancia única (cacheada) de Settings."""
    return Settings()
