"""Recuperación top-k de fragmentos desde Qdrant."""

from app.core.config import Settings
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.rag.schemas import Fragmento


class Retriever:
    """Busca los k fragmentos más similares a una consulta."""

    def __init__(self, settings: Settings, embeddings: EmbeddingsClient) -> None:
        """Guardará settings y el cliente de embeddings; preparará QdrantClient."""
        pass

    def buscar(self, query: str, top_k: int | None = None) -> list[Fragmento]:
        """Embeberá la consulta y devolverá los top-k fragmentos (por defecto RAG_TOP_K)."""
        raise NotImplementedError
