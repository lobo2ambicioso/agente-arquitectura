"""Endpoint de prueba del agente: clasificar -> (recuperar) -> decidir -> (extraer). Sin respuesta final."""

import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.core.deps import get_classifier, get_extractor, get_llm_classifier, get_retriever, get_trace_store
from app.modules.agent.classifier import Classifier
from app.modules.agent.decision import TIPOS_RAG, decidir, supera_umbral
from app.modules.agent.extractor import TopologyExtractor
from app.modules.agent.schemas import Accion, AgentDebugRequest, AgentDebugResponse
from app.modules.embeddings.client import EmbeddingsError
from app.modules.llm.client import LLMClient, LLMError
from app.modules.rag.retriever import ColeccionNoExiste, Retriever
from app.modules.traces.schemas import FragmentoTraza, Traza
from app.modules.traces.store import TraceStore

router = APIRouter(prefix="/agent", tags=["agent"])


def _ms(inicio: float) -> int:
    return round((time.perf_counter() - inicio) * 1000)


@router.post("/debug", response_model=AgentDebugResponse)
def debug(
    req: AgentDebugRequest,
    settings: Settings = Depends(get_settings),
    classifier: Classifier = Depends(get_classifier),
    retriever: Retriever = Depends(get_retriever),
    extractor: TopologyExtractor = Depends(get_extractor),
    llm: LLMClient = Depends(get_llm_classifier),
    traces: TraceStore = Depends(get_trace_store),
) -> AgentDebugResponse:
    """Muestra la clasificación, la decisión (con su regla) y, si es CALCULO, la topología extraída."""
    traza = Traza(
        traza_id=TraceStore.nuevo_id(), timestamp=datetime.now(timezone.utc), pregunta=req.texto, modelo=llm.modelo
    )
    fragmentos = []
    topologia = None
    try:
        inicio = time.perf_counter()
        clasificacion = classifier.clasificar(req.texto)
        traza.latencias_ms["clasificar"] = _ms(inicio)
        traza.clasificacion = clasificacion

        # Solo se consulta el corpus cuando la decisión depende de ello (R4/R5).
        if clasificacion.tipo in TIPOS_RAG:
            inicio = time.perf_counter()
            fragmentos = retriever.search(req.texto)
            traza.latencias_ms["recuperar"] = _ms(inicio)
            traza.fragmentos = [FragmentoTraza.de(f) for f in fragmentos]

        decision = decidir(clasificacion, supera_umbral(fragmentos, settings.rag_min_score))
        traza.decision = decision

        if decision.accion == Accion.TOOL:
            inicio = time.perf_counter()
            topologia = extractor.extraer_topologia(req.texto)
            traza.latencias_ms["extraer"] = _ms(inicio)
            traza.tool_input = topologia.model_dump(exclude_none=True) if topologia else None
    except ColeccionNoExiste as exc:
        traza.error = str(exc)
        traces.guardar(traza)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (EmbeddingsError, LLMError) as exc:
        traza.error = str(exc)
        traces.guardar(traza)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    traces.guardar(traza)
    return AgentDebugResponse(
        clasificacion=clasificacion,
        decision=decision,
        topologia=topologia,
        fragmentos=fragmentos,
        latencias_ms=traza.latencias_ms,
        traza_id=traza.traza_id,
    )
