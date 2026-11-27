"""Configuración de la aplicación leída desde variables de entorno / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parámetros de configuración. Todos tienen valor por defecto seguro (sin secretos)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "agente-arquitectura"
    log_level: str = "INFO"

    # Telegram (long polling)
    telegram_bot_token: SecretStr | None = None

    # LLM
    llm_provider: Literal["ollama", "openrouter"] = "ollama"
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model_classifier: str = ""
    llm_model_answer: str = ""

    # Embeddings
    embeddings_provider: Literal["ollama"] = "ollama"
    embeddings_model: str = "bge-m3"
    embeddings_dim: int = 1024

    # Servicios
    ollama_url: str = "http://ollama:11434"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "corpus"

    # RAG
    rag_top_k: int = 5
    # Similitud coseno mínima: los fragmentos por debajo se descartan antes de llegar al LLM.
    rag_min_score: float = Field(0.40, ge=-1.0, le=1.0)
    chunk_size: int = 1000
    chunk_overlap: int = 150
    corpus_dir: Path = Path("corpus")
    adr_dir: Path = Path("docs/adr")
    # Patrones excluidos de la ingesta (glob, comparado desde la derecha: "corpus/README.md", "*.draft.md").
    # En .env como JSON: INGEST_EXCLUDE=["corpus/README.md","corpus/fuentes.md"]
    ingest_exclude: list[str] = ["corpus/README.md", "corpus/fuentes.md"]
    # Un ADR con menos caracteres de texto real (sin encabezados) se considera plantilla sin rellenar.
    adr_min_chars: int = 200

    # Few-shot dinámico (Ruta 2): ejemplos del banco insertados en la redacción de RAG y TOOL.
    fewshot_enabled: bool = True
    fewshot_n: int = Field(3, ge=0, le=10)
    fewshot_bank_dir: Path = Path("app/modules/fewshot/bank")
    qdrant_fewshot_collection: str = "fewshot"

    # Almacenamiento del corpus (Cloudflare R2, S3-compatible). Los archivos se suben a mano a R2;
    # el servidor solo descarga a CORPUS_DIR y reindexa lo que cambió.
    storage_backend: Literal["r2", "mock"] = "mock"
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: SecretStr | None = None
    r2_bucket: str = ""
    r2_prefix: str = "corpus/"
    mock_r2_dir: Path = Path("data/mock_r2")  # bucket simulado: data/mock_r2/<R2_PREFIX>

    # Sincronización R2 -> corpus/ (cron en el servicio "agente")
    sync_enabled: bool = True
    sync_interval_hours: float = Field(5, gt=0)
    sync_on_startup: bool = True
    sync_manifest_path: Path = Path("data/sync_manifest.json")
    sync_history_path: Path = Path("data/sync_history.jsonl")

    # Protege /sync/* y POST /rag/ingest (header X-API-Key). Sin valor, esos endpoints responden 503.
    admin_api_key: SecretStr | None = None

    @property
    def r2_endpoint_url(self) -> str:
        """https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com"""
        return f"https://{self.r2_account_id}.r2.cloudflarestorage.com"

    # Trazas
    # Un fichero JSONL por día: data/traces/AAAA-MM-DD.jsonl
    traces_dir: Path = Path("data/traces")

    # Timeout de las comprobaciones de /health (segundos)
    health_timeout_s: float = 2.0

    @model_validator(mode="after")
    def _validar_llm(self) -> "Settings":
        """Falla al arrancar si falta configuración del LLM, indicando qué variables."""
        faltan = [
            var
            for var, valor in (
                ("LLM_MODEL_CLASSIFIER", self.llm_model_classifier),
                ("LLM_MODEL_ANSWER", self.llm_model_answer),
            )
            if not valor.strip()
        ]
        if self.llm_provider == "openrouter" and (
            self.openrouter_api_key is None or not self.openrouter_api_key.get_secret_value().strip()
        ):
            faltan.append("OPENROUTER_API_KEY")
        if faltan:
            raise ValueError(
                f"Configuración incompleta para LLM_PROVIDER={self.llm_provider}: "
                f"define {', '.join(faltan)} en .env."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Devuelve una instancia única (cacheada) de Settings."""
    return Settings()
