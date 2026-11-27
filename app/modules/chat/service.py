"""Orquestador del chat: clasificar -> decidir -> responder."""

from app.modules.agent.classifier import Classifier, TipoPregunta
from app.modules.agent.decision import Accion
from app.modules.chat.schemas import ChatRequest, ChatResponse
from app.modules.fewshot.selector import FewShotSelector
from app.modules.llm.client import LLMClient
from app.modules.rag.retriever import Retriever
from app.modules.rag.schemas import Fragmento
from app.modules.tools.availability import AvailabilityService
from app.modules.traces.schemas import Traza
from app.modules.traces.store import TraceStore


class ChatService:
    """Coordina clasificación, decisión, ejecución de la acción y trazado."""

    def __init__(
        self,
        classifier: Classifier,
        retriever: Retriever,
        availability: AvailabilityService,
        selector: FewShotSelector,
        llm: LLMClient,
        traces: TraceStore,
    ) -> None:
        """Guardará las dependencias inyectadas."""
        pass

    def responder(self, req: ChatRequest) -> ChatResponse:
        """Flujo completo: clasificar, decidir, ejecutar acción, generar respuesta y guardar traza."""
        raise NotImplementedError

    def _responder_rag(self, texto: str, tipo: TipoPregunta, traza: Traza) -> tuple[str, list[Fragmento]]:
        """Recuperará fragmentos, añadirá few-shot y generará una respuesta citando fuentes."""
        raise NotImplementedError

    def _responder_tool(self, texto: str, tipo: TipoPregunta, traza: Traza) -> str:
        """Extraerá parámetros, ejecutará la herramienta y redactará la explicación."""
        raise NotImplementedError

    def _responder_directo(self, texto: str, traza: Traza) -> str:
        """Generará una respuesta directa sin recuperación ni herramientas."""
        raise NotImplementedError

    def _ejecutar(self, accion: Accion, texto: str, tipo: TipoPregunta, traza: Traza) -> tuple[str, list[Fragmento]]:
        """Despachará a _responder_rag / _responder_tool / _responder_directo según la acción."""
        raise NotImplementedError
