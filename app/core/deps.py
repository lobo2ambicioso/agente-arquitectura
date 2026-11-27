"""Proveedores de dependencias para FastAPI Depends() (estilo providers de Nest.js).

Las funciones get_* se usan con Depends() en los routers. build_chat_service() compone
el mismo grafo fuera de FastAPI (lo usa el bot de Telegram, en proceso).
"""

import secrets
from functools import lru_cache

from fastapi import Depends, Header, HTTPException, status
from qdrant_client import QdrantClient

from app.core.config import Settings, get_settings
from app.modules.agent.classifier import Classifier
from app.modules.agent.extractor import TopologyExtractor
from app.modules.chat.memory import MemoriaChat
from app.modules.chat.service import ChatService
from app.modules.embeddings.client import EmbeddingsClient, create_embeddings_client
from app.modules.fewshot.selector import FewShotSelector
from app.modules.llm.client import LLMClient, create_llm_client
from app.modules.llm.service import AnswerService
from app.modules.rag.ingest import Ingestor
from app.modules.rag.retriever import Retriever
from app.modules.storage.client import StorageClient, StorageNoConfigurado, create_storage_client
from app.modules.storage.sync import SyncService
from app.modules.tools.availability import AvailabilityService
from app.modules.traces.store import TraceStore


@lru_cache
def _qdrant_client(url: str) -> QdrantClient:
    return QdrantClient(url=url)


_embeddings_cache: dict[tuple, EmbeddingsClient] = {}
_llm_cache: dict[tuple, LLMClient] = {}


def _llm_client(settings: Settings, model: str) -> LLMClient:
    """Reutiliza el cliente (y su pool HTTP) mientras no cambie la configuración."""
    clave = (
        settings.llm_provider,
        model,
        settings.ollama_url,
        settings.openrouter_base_url,
        settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else "",
    )
    if clave not in _llm_cache:
        _llm_cache[clave] = create_llm_client(settings, model)
    return _llm_cache[clave]


def get_qdrant_client(settings: Settings = Depends(get_settings)) -> QdrantClient:
    """Cliente Qdrant compartido (uno por QDRANT_URL)."""
    return _qdrant_client(settings.qdrant_url)


def get_embeddings_client(settings: Settings = Depends(get_settings)) -> EmbeddingsClient:
    """Cliente de embeddings según EMBEDDINGS_PROVIDER (reutilizado mientras no cambie la config)."""
    clave = (settings.embeddings_provider, settings.ollama_url, settings.embeddings_model, settings.embeddings_dim)
    if clave not in _embeddings_cache:
        _embeddings_cache[clave] = create_embeddings_client(settings)
    return _embeddings_cache[clave]


def get_llm_classifier(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Cliente LLM con LLM_MODEL_CLASSIFIER."""
    return _llm_client(settings, settings.llm_model_classifier)


def get_llm_answer(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Cliente LLM con LLM_MODEL_ANSWER."""
    return _llm_client(settings, settings.llm_model_answer)


def get_answer_service(llm: LLMClient = Depends(get_llm_answer)) -> AnswerService:
    """Respuestas con contexto RAG usando LLM_MODEL_ANSWER."""
    return AnswerService(llm)


def get_retriever(
    settings: Settings = Depends(get_settings),
    embeddings: EmbeddingsClient = Depends(get_embeddings_client),
    qdrant: QdrantClient = Depends(get_qdrant_client),
) -> Retriever:
    """Recuperador top-k sobre Qdrant."""
    return Retriever(settings, embeddings, qdrant)


def get_ingestor(
    settings: Settings = Depends(get_settings),
    embeddings: EmbeddingsClient = Depends(get_embeddings_client),
    qdrant: QdrantClient = Depends(get_qdrant_client),
) -> Ingestor:
    """Servicio de ingesta del corpus."""
    return Ingestor(settings, embeddings, qdrant)


def get_availability_service() -> AvailabilityService:
    """Servicio de cálculo de disponibilidad."""
    return AvailabilityService()


def get_fewshot_selector(
    settings: Settings = Depends(get_settings),
    embeddings: EmbeddingsClient = Depends(get_embeddings_client),
    qdrant: QdrantClient = Depends(get_qdrant_client),
) -> FewShotSelector:
    """Selector de ejemplos few-shot (colección QDRANT_FEWSHOT_COLLECTION)."""
    return FewShotSelector(settings, embeddings, qdrant)


def get_classifier(llm: LLMClient = Depends(get_llm_classifier)) -> Classifier:
    """Clasificador de tipo de pregunta."""
    return Classifier(llm)


def get_extractor(llm: LLMClient = Depends(get_llm_classifier)) -> TopologyExtractor:
    """Extractor de topología de disponibilidad (usa LLM_MODEL_CLASSIFIER)."""
    return TopologyExtractor(llm)


def get_trace_store(settings: Settings = Depends(get_settings)) -> TraceStore:
    """Almacén de trazas JSONL (un fichero por día en TRACES_DIR)."""
    return TraceStore(settings.traces_dir)


@lru_cache
def get_memoria() -> MemoriaChat:
    """Memoria corta compartida por todas las peticiones del proceso (últimas 3 interacciones por chat)."""
    return MemoriaChat(por_chat=3)


def get_chat_service(
    settings: Settings = Depends(get_settings),
    classifier: Classifier = Depends(get_classifier),
    retriever: Retriever = Depends(get_retriever),
    extractor: TopologyExtractor = Depends(get_extractor),
    availability: AvailabilityService = Depends(get_availability_service),
    llm: LLMClient = Depends(get_llm_answer),
    traces: TraceStore = Depends(get_trace_store),
    memoria: MemoriaChat = Depends(get_memoria),
    selector: FewShotSelector = Depends(get_fewshot_selector),
) -> ChatService:
    """Orquestador del chat con todas sus dependencias."""
    return ChatService(
        classifier,
        retriever,
        extractor,
        availability,
        llm,
        traces,
        memoria,
        selector,
        min_score=settings.rag_min_score,
        fewshot_enabled=settings.fewshot_enabled,
    )


def build_chat_service(settings: Settings | None = None) -> ChatService:
    """Compone ChatService sin FastAPI (para el bot de Telegram)."""
    settings = settings or get_settings()
    embeddings = get_embeddings_client(settings)
    qdrant = get_qdrant_client(settings)
    llm_classifier = get_llm_classifier(settings)
    return get_chat_service(
        settings=settings,
        classifier=get_classifier(llm_classifier),
        retriever=get_retriever(settings, embeddings, qdrant),
        extractor=get_extractor(llm_classifier),
        availability=get_availability_service(),
        llm=get_llm_answer(settings),
        traces=get_trace_store(settings),
        memoria=get_memoria(),
        selector=get_fewshot_selector(settings, embeddings, qdrant),
    )


# ---------------------------------------------------------------- administración y sincronización


def require_admin_key(
    x_api_key: str | None = Header(None, alias="X-API-Key"), settings: Settings = Depends(get_settings)
) -> None:
    """Exige X-API-Key == ADMIN_API_KEY. Sin ADMIN_API_KEY configurada, cierra (503) en vez de abrir."""
    esperada = settings.admin_api_key.get_secret_value() if settings.admin_api_key else ""
    if not esperada:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "ADMIN_API_KEY no está configurada en el servidor.")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), esperada.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Falta la cabecera X-API-Key o no es válida.", headers={"WWW-Authenticate": "X-API-Key"}
        )


def get_storage_client(settings: Settings = Depends(get_settings)) -> StorageClient:
    """Bucket del corpus según STORAGE_BACKEND (r2 | mock)."""
    try:
        return create_storage_client(settings)
    except StorageNoConfigurado as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


def get_sync_service(
    settings: Settings = Depends(get_settings),
    storage: StorageClient = Depends(get_storage_client),
    ingestor: Ingestor = Depends(get_ingestor),
) -> SyncService:
    """Sincronización bucket -> corpus/ -> Qdrant."""
    return SyncService(settings, storage, ingestor)


def build_sync_service(settings: Settings | None = None) -> SyncService:
    """Compone SyncService sin FastAPI (lo usa el cron del lifespan). Lanza StorageNoConfigurado si falta config."""
    settings = settings or get_settings()
    embeddings = get_embeddings_client(settings)
    ingestor = get_ingestor(settings, embeddings, get_qdrant_client(settings))
    return SyncService(settings, create_storage_client(settings), ingestor)
