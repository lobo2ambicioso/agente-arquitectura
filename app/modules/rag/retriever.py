"""Recuperación top-k de fragmentos desde Qdrant."""

from app.core.config import Settings
from app.modules.rag.schemas import Fragmento


class Retriever:
    """Busca los k fragmentos más similares a una consulta."""

    def __init__(self, settings: Settings) -> None:
        """Preparará cliente Qdrant y modelo de embeddings."""
        pass

    def buscar(self, query: str, top_k: int | None = None) -> list[Fragmento]:
        """Embeberá la consulta y devolverá los top-k fragmentos (por defecto RAG_TOP_K)."""
        raise NotImplementedError

    def _embeber(self, texto: str) -> list[float]:
        """Devolverá el vector de embedding del texto."""
        raise NotImplementedError
