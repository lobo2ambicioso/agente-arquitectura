"""Orquestador del chat: clasificar -> recuperar -> decidir -> ejecutar -> redactar -> trazar.

Cada etapa corre dentro de `_etapa(nombre)`, que mide su latencia y, si falla, etiqueta la
excepción con el nombre de la etapa. responder() la captura, la deja en la traza y devuelve
un mensaje amable: el flujo nunca rompe hacia el usuario.
"""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from app.modules.agent.classifier import Classifier
from app.modules.agent.decision import TIPOS_RAG, decidir, supera_umbral
from app.modules.agent.extractor import TopologyExtractor
from app.modules.agent.schemas import Accion, Clasificacion, Decision
from app.modules.chat.memory import Interaccion, MemoriaChat
from app.modules.chat.prompts import (
    MENSAJE_ACLARAR_TOPOLOGIA,
    MENSAJE_ERROR,
    MENSAJE_NO_CORPUS,
    MENSAJE_PRESENTACION,
    MENSAJE_RESET,
    SYSTEM_PROMPT_HERRAMIENTA,
    mensaje_aclarar,
)
from app.modules.chat.schemas import FUENTE_HERRAMIENTA, ChatRequest, ChatResponse
from app.modules.llm.client import LLMClient
from app.modules.llm.schemas import Fuente
from app.modules.llm.service import AnswerService
from app.modules.rag.retriever import Retriever
from app.modules.rag.schemas import Fragmento
from app.modules.tools.availability import AvailabilityService
from app.modules.tools.schemas import AvailabilityRequest, AvailabilityResponse
from app.modules.traces.schemas import FragmentoTraza, Traza
from app.modules.traces.store import TraceStore

logger = logging.getLogger(__name__)

COMANDO_RESET = "/reset"
MAX_CHARS_HISTORIAL = 600  # por respuesta previa, para no inflar el prompt


class ErrorEtapa(Exception):
    """Excepción de una etapa, con el nombre de la etapa."""

    def __init__(self, etapa: str, causa: Exception) -> None:
        super().__init__(f"{etapa}: {type(causa).__name__}: {causa}")
        self.etapa = etapa
        self.causa = causa


def _ms(inicio: float) -> int:
    return round((time.perf_counter() - inicio) * 1000)


class ChatService:
    """Coordina clasificación, decisión, ejecución de la acción, memoria y trazado."""

    def __init__(
        self,
        classifier: Classifier,
        retriever: Retriever,
        extractor: TopologyExtractor,
        availability: AvailabilityService,
        answer: AnswerService,
        llm: LLMClient,
        traces: TraceStore,
        memoria: MemoriaChat,
        min_score: float,
    ) -> None:
        self._classifier = classifier
        self._retriever = retriever
        self._extractor = extractor
        self._availability = availability
        self._answer = answer
        self._llm = llm  # redacta el resultado de la herramienta (LLM_MODEL_ANSWER)
        self._traces = traces
        self._memoria = memoria
        self._min_score = min_score

    # ---------------------------------------------------------------- API pública

    def reset(self, chat_id: str) -> None:
        """Borra la memoria corta del chat (/reset)."""
        self._memoria.borrar(chat_id)

    def responder(self, req: ChatRequest) -> ChatResponse:
        """Flujo completo. Siempre devuelve una respuesta y siempre guarda la traza."""
        inicio_total = time.perf_counter()
        traza = Traza(
            traza_id=TraceStore.nuevo_id(),
            timestamp=datetime.now(timezone.utc),
            pregunta=req.texto,
            chat_id=req.chat_id,
            modelo=self._llm.modelo,
        )

        if req.texto.strip().lower() == COMANDO_RESET:
            self.reset(req.chat_id)
            respuesta, fuentes, accion = MENSAJE_RESET, [], Accion.DIRECTO
        else:
            try:
                respuesta, fuentes, accion = self._procesar(req, traza)
                self._memoria.agregar(req.chat_id, req.texto, respuesta)
            except ErrorEtapa as exc:
                logger.exception("Error en la etapa '%s' (traza %s)", exc.etapa, traza.traza_id)
                traza.error = str(exc)
                respuesta, fuentes, accion = MENSAJE_ERROR, [], Accion.DIRECTO

        traza.respuesta = respuesta
        traza.latencias_ms["total"] = _ms(inicio_total)
        self._guardar_traza(traza)
        return ChatResponse(respuesta=respuesta, fuentes=fuentes, accion=accion, traza_id=traza.traza_id)

    # ---------------------------------------------------------------- flujo

    def _procesar(self, req: ChatRequest, traza: Traza) -> tuple[str, list[Fuente], Accion]:
        historial = self._memoria.historial(req.chat_id)

        with self._etapa("clasificar", traza):
            clasificacion = self._classifier.clasificar(req.texto)
        traza.clasificacion = clasificacion

        # Solo se consulta el corpus si el tipo lo puede necesitar (no CALCULO ni DIRECTO).
        fragmentos: list[Fragmento] = []
        if clasificacion.tipo in TIPOS_RAG:
            with self._etapa("recuperar", traza):
                fragmentos = [f for f in self._retriever.search(req.texto) if f.score >= self._min_score]
            traza.fragmentos = [FragmentoTraza.de(f) for f in fragmentos]

        with self._etapa("decidir", traza):
            decision = decidir(clasificacion, supera_umbral(fragmentos, self._min_score))
        traza.decision = decision

        return self._ejecutar(decision, clasificacion, req.texto, fragmentos, historial, traza)

    def _ejecutar(
        self,
        decision: Decision,
        clasificacion: Clasificacion,
        texto: str,
        fragmentos: list[Fragmento],
        historial: list[Interaccion],
        traza: Traza,
    ) -> tuple[str, list[Fuente], Accion]:
        if decision.accion == Accion.TOOL:
            return self._responder_tool(texto, historial, traza)

        if decision.accion == Accion.RAG:
            with self._etapa("redactar", traza):
                resultado = self._answer.responder_con_contexto(_con_historial(texto, historial), fragmentos)
            return resultado.respuesta, resultado.fuentes, Accion.RAG

        if decision.accion == Accion.DIRECTO:
            # R5: el corpus no cubre la pregunta. R2: saludo o meta-pregunta. Ambas sin LLM.
            texto_fijo = MENSAJE_NO_CORPUS if decision.regla == "R5" else MENSAJE_PRESENTACION
            return texto_fijo, [], Accion.DIRECTO

        # Accion.ACLARAR (R3)
        return mensaje_aclarar(clasificacion.tipo), [], Accion.ACLARAR

    def _responder_tool(self, texto: str, historial: list[Interaccion], traza: Traza) -> tuple[str, list[Fuente], Accion]:
        with self._etapa("extraer", traza):
            topologia = self._extractor.extraer_topologia(texto)
        if topologia is None:
            return MENSAJE_ACLARAR_TOPOLOGIA, [], Accion.ACLARAR
        traza.tool_input = topologia.model_dump(exclude_none=True)

        with self._etapa("calcular", traza):
            resultado = self._availability.calcular(topologia)
        traza.tool_output = resultado.model_dump()

        with self._etapa("redactar", traza):
            respuesta = self._llm.generar(
                SYSTEM_PROMPT_HERRAMIENTA, _mensajes_herramienta(texto, topologia, resultado, historial), temperatura=0.0
            )
        return respuesta, [FUENTE_HERRAMIENTA], Accion.TOOL

    # ---------------------------------------------------------------- utilidades

    @contextmanager
    def _etapa(self, nombre: str, traza: Traza) -> Iterator[None]:
        """Mide la latencia de la etapa y etiqueta cualquier excepción con su nombre."""
        inicio = time.perf_counter()
        try:
            yield
        except Exception as exc:
            raise ErrorEtapa(nombre, exc) from exc
        finally:
            traza.latencias_ms[nombre] = _ms(inicio)

    def _guardar_traza(self, traza: Traza) -> None:
        """Un fallo al escribir la traza se registra en el log pero no afecta a la respuesta."""
        try:
            self._traces.guardar(traza)
        except Exception:
            logger.exception("No se pudo guardar la traza %s", traza.traza_id)


def _recortar(texto: str) -> str:
    return texto if len(texto) <= MAX_CHARS_HISTORIAL else texto[:MAX_CHARS_HISTORIAL] + "…"


def _con_historial(texto: str, historial: list[Interaccion]) -> str:
    """Para RAG: AnswerService recibe una sola pregunta, así que el historial va delante, marcado como no-fuente."""
    if not historial:
        return texto
    previa = "\n".join(f"Usuario: {i.pregunta}\nAsistente: {_recortar(i.respuesta)}" for i in historial)
    return (
        "Conversación previa (solo para entender a qué se refiere la pregunta; NO es una fuente):\n"
        f"{previa}\n\nPregunta actual: {texto}"
    )


def _mensajes_herramienta(
    texto: str, topologia: AvailabilityRequest, resultado: AvailabilityResponse, historial: list[Interaccion]
) -> list[dict[str, str]]:
    """Para TOOL: el historial como turnos reales y, al final, la pregunta con los JSON de la herramienta."""
    mensajes: list[dict[str, str]] = []
    for i in historial:
        mensajes += [{"role": "user", "content": i.pregunta}, {"role": "assistant", "content": _recortar(i.respuesta)}]
    contenido = (
        f"Pregunta: {texto}\n\n"
        f"Topología interpretada:\n{topologia.model_dump_json(exclude_none=True)}\n\n"
        f"resultado:\n{json.dumps(resultado.model_dump(), ensure_ascii=False)}"
    )
    return [*mensajes, {"role": "user", "content": contenido}]
