"""Clientes de embeddings intercambiables, elegidos por EMBEDDINGS_PROVIDER."""

from abc import ABC, abstractmethod

from app.core.config import Settings


class EmbeddingsClient(ABC):
    """Interfaz común para cualquier proveedor de embeddings."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Devolverá un vector por cada texto, en el mismo orden."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensión de los vectores producidos (debe coincidir con EMBEDDINGS_DIM)."""
        raise NotImplementedError


class OllamaEmbeddingsClient(EmbeddingsClient):
    """Embeddings servidos por Ollama local (por defecto bge-m3, 1024 dimensiones)."""

    def __init__(self, base_url: str, model: str, dimension: int, timeout_s: float = 60.0) -> None:
        """Guardará URL, modelo y dimensión, y preparará un httpx.Client."""
        pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Hará POST {OLLAMA_URL}/api/embed con {"model", "input": texts} y devolverá "embeddings".

        Procesará en lotes y validará que cada vector tenga la dimensión esperada.
        """
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        """Devolverá la dimensión configurada (EMBEDDINGS_DIM)."""
        raise NotImplementedError


def create_embeddings_client(settings: Settings) -> EmbeddingsClient:
    """Instancia el cliente de embeddings según EMBEDDINGS_PROVIDER.

    Para añadir otro proveedor: implementar EmbeddingsClient y añadir una rama aquí.
    """
    if settings.embeddings_provider == "ollama":
        return OllamaEmbeddingsClient(
            base_url=settings.ollama_url,
            model=settings.embeddings_model,
            dimension=settings.embeddings_dim,
        )
    raise ValueError(f"EMBEDDINGS_PROVIDER no soportado: {settings.embeddings_provider}")
