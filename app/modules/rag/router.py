"""Controller del módulo RAG."""

from pathlib import Path

from fastapi import APIRouter, Depends, Query

from app.core.deps import get_ingestor, get_retriever
from app.modules.rag.ingest import Ingestor
from app.modules.rag.retriever import Retriever
from app.modules.rag.schemas import IngestRequest, IngestResponse, SearchResponse

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest, ingestor: Ingestor = Depends(get_ingestor)) -> IngestResponse:
    """Ingiere el corpus en Qdrant."""
    ruta = Path(req.ruta) if req.ruta else None
    return ingestor.ingestar(ruta, req.recrear_coleccion)


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, description="Consulta"),
    k: int | None = Query(None, ge=1, le=50, description="Número de fragmentos (top-k)"),
    retriever: Retriever = Depends(get_retriever),
) -> SearchResponse:
    """Devuelve los top-k fragmentos para la consulta."""
    return SearchResponse(query=q, fragmentos=retriever.buscar(q, k))
