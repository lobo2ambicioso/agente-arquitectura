"""Endpoints del few-shot dinámico: indexar el banco y comparar con/sin ejemplos."""

from fastapi import APIRouter, Depends, HTTPException

from app.core.deps import get_chat_service, get_fewshot_selector
from app.modules.chat.service import ChatService, ErrorEtapa
from app.modules.embeddings.client import EmbeddingsError
from app.modules.fewshot.schemas import CompareRequest, CompareResponse, IndexFewShotResponse
from app.modules.fewshot.selector import BancoInvalido, FewShotNoIndexado, FewShotSelector

router = APIRouter(prefix="/fewshot", tags=["fewshot"])


@router.post("/index", response_model=IndexFewShotResponse)
def index(selector: FewShotSelector = Depends(get_fewshot_selector)) -> IndexFewShotResponse:
    """Valida bank/*.yaml y (re)crea la colección QDRANT_FEWSHOT_COLLECTION con sus preguntas."""
    try:
        return selector.indexar()
    except BancoInvalido as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EmbeddingsError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest, service: ChatService = Depends(get_chat_service)) -> CompareResponse:
    """La misma pregunta redactada sin y con few-shot (misma clasificación, fragmentos y decisión)."""
    try:
        return service.comparar(req.pregunta)
    except ErrorEtapa as exc:
        status = 409 if isinstance(exc.causa, FewShotNoIndexado) else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc
