"""Endpoint de prueba del LLM con contexto RAG."""

import time

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.deps import get_answer_service, get_retriever
from app.modules.embeddings.client import EmbeddingsError
from app.modules.llm.client import LLMError
from app.modules.llm.schemas import AskRequest, AskResponse, InfoGeneracion
from app.modules.llm.service import AnswerService
from app.modules.rag.retriever import ColeccionNoExiste, Retriever

router = APIRouter(prefix="/llm", tags=["llm"])


@router.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    debug: bool = Query(False, description="Incluye finish_reason y tokens de la llamada al LLM"),
    retriever: Retriever = Depends(get_retriever),
    answer: AnswerService = Depends(get_answer_service),
) -> AskResponse:
    """Recupera k fragmentos y responde citando solo esos fragmentos."""
    inicio = time.perf_counter()
    try:
        fragmentos = retriever.search(req.pregunta, req.k)
        resultado = answer.responder_con_contexto(req.pregunta, fragmentos)
    except ColeccionNoExiste as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (EmbeddingsError, LLMError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(
        respuesta=resultado.respuesta,
        fuentes=resultado.fuentes,
        fragmentos=fragmentos,
        modelo=answer.modelo,
        latencia_ms=round((time.perf_counter() - inicio) * 1000),
        debug=(resultado.generacion or InfoGeneracion()) if debug else None,
    )
