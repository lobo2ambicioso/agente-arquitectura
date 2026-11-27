"""Proveedores de dependencias para FastAPI Depends() (estilo providers de Nest.js)."""

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.modules.agent.classifier import Classifier
from app.modules.chat.service import ChatService
from app.modules.fewshot.selector import FewShotSelector
from app.modules.llm.client import LLMClient, create_llm_client
from app.modules.rag.ingest import Ingestor
from app.modules.rag.retriever import Retriever
from app.modules.tools.availability import AvailabilityService
from app.modules.traces.store import TraceStore


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Devuelve el cliente LLM según LLM_PROVIDER."""
    return create_llm_client(settings)


def get_retriever(settings: Settings = Depends(get_settings)) -> Retriever:
    """Devuelve el recuperador top-k sobre Qdrant."""
    return Retriever(settings)


def get_ingestor(settings: Settings = Depends(get_settings)) -> Ingestor:
    """Devuelve el servicio de ingesta del corpus."""
    return Ingestor(settings)


def get_availability_service() -> AvailabilityService:
    """Devuelve el servicio de cálculo de disponibilidad."""
    return AvailabilityService()


def get_fewshot_selector(settings: Settings = Depends(get_settings)) -> FewShotSelector:
    """Devuelve el selector de ejemplos few-shot."""
    return FewShotSelector(settings.fewshot_bank_dir)


def get_classifier(llm: LLMClient = Depends(get_llm_client)) -> Classifier:
    """Devuelve el clasificador de tipo de pregunta."""
    return Classifier(llm)


def get_trace_store(settings: Settings = Depends(get_settings)) -> TraceStore:
    """Devuelve el almacén de trazas JSONL."""
    return TraceStore(settings.traces_path)


def get_chat_service(
    classifier: Classifier = Depends(get_classifier),
    retriever: Retriever = Depends(get_retriever),
    availability: AvailabilityService = Depends(get_availability_service),
    selector: FewShotSelector = Depends(get_fewshot_selector),
    llm: LLMClient = Depends(get_llm_client),
    traces: TraceStore = Depends(get_trace_store),
) -> ChatService:
    """Devuelve el orquestador del chat con todas sus dependencias."""
    return ChatService(classifier, retriever, availability, selector, llm, traces)
