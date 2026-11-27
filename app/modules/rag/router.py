"""Controller del módulo RAG."""

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.deps import get_ingestor, get_retriever, require_admin_key
from app.modules.embeddings.client import EmbeddingsError
from app.modules.rag.ingest import Ingestor
from app.modules.rag.retriever import ColeccionNoExiste, Retriever
from app.modules.rag.schemas import Fragmento, IngestRequest, IngestResponse, StatsResponse

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_admin_key)])
def ingest(req: IngestRequest | None = None, ingestor: Ingestor = Depends(get_ingestor)) -> IngestResponse:
    """Ingiere corpus/*.pdf, corpus/*.md y docs/adr/*.md en Qdrant. `reset` recrea la colección."""
    try:
        return ingestor.ingestar(reset=req.reset if req else False)
    except EmbeddingsError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/search", response_model=list[Fragmento])
def search(
    q: str = Query(..., min_length=1, description="Consulta"),
    k: int | None = Query(None, ge=1, le=50, description="Número de fragmentos (por defecto RAG_TOP_K)"),
    retriever: Retriever = Depends(get_retriever),
) -> list[Fragmento]:
    """Devuelve los top-k fragmentos más similares a la consulta."""
    try:
        return retriever.search(q, k)
    except ColeccionNoExiste as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbeddingsError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/stats", response_model=StatsResponse)
def stats(retriever: Retriever = Depends(get_retriever)) -> StatsResponse:
    """Puntos en la colección y documentos distintos."""
    return retriever.stats()
