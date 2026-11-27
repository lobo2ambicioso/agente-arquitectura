"""Orquestador del chat: clasificar -> recuperar -> decidir -> ejecutar -> (few-shot) -> redactar -> trazar.

Cada etapa corre dentro de `_etapa(nombre)`, que mide su latencia y, si falla, etiqueta la
excepción con el nombre de la etapa. responder() la captura, la deja en la traza y devuelve
un mensaje amable: el flujo nunca rompe hacia el usuario.

La selección few-shot es la única etapa opcional: si falla se registra y se redacta sin ejemplos.
"""

import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from app.modules.agent.classifier import Classifier
from app.modules.agent.decision import TIPOS_RAG, decidir, supera_umbral
from app.modules.agent.extractor import TopologyExtractor
from app.modules.agent.schemas import Accion, Clasificacion, Decision, TipoPregunta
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
from app.modules.fewshot.schemas import CompareResponse, EjemploFewShot, Variante
from app.modules.fewshot.selector import FewShotSelector
from app.modules.llm.client import LLMClient
from app.modules.llm.prompts import SYSTEM_PROMPT_RAG, build_rag_mensajes, mensajes_fewshot
from app.modules.llm.schemas import Fuente
from app.modules.llm.service import fuentes_citadas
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


@dataclass
class Preparacion:
    """Lo que se decide antes de redactar: no depende del few-shot."""

    clasificacion: Clasificacion
    fragmentos: list[Fragmento]
    decision: Decision


@dataclass
class Calculo:
    topologia: AvailabilityRequest
    resultado: AvailabilityResponse


def _ms(inicio: float) -> int:
    return round((time.perf_counter() - inicio) * 1000)


class ChatService:
    """Coordina clasificación, decisión, ejecución, few-shot, memoria y trazado."""

    def __init__(
        self,
        classifier: Classifier,
        retriever: Retriever,
        extractor: TopologyExtractor,
        availability: AvailabilityService,
        llm: LLMClient,
        traces: TraceStore,
        memoria: MemoriaChat,
        selector: FewShotSelector,
        *,
        min_score: float,
        fewshot_enabled: bool,
    ) -> None:
        self._classifier = classifier
        self._retriever = retriever
        self._extractor = extractor
        self._availability = availability
        self._llm = llm  # redacción de RAG y TOOL (LLM_MODEL_ANSWER)
        self._traces = traces
        self._memoria = memoria
        self._selector = selector
        self._min_score = min_score
        self._fewshot_enabled = fewshot_enabled

    # ---------------------------------------------------------------- API pública

    def reset(self, chat_id: str) -> None:
        """Borra la memoria corta del chat (/reset)."""
        self._memoria.borrar(chat_id)

    def responder(self, req: ChatRequest) -> ChatResponse:
        """Flujo completo. Siempre devuelve una respuesta y siempre guarda la traza."""
        inicio_total = time.perf_counter()
        traza = self._nueva_traza(req.texto, req.chat_id)
        traza.fewshot_enabled = self._fewshot_enabled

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

    def comparar(self, pregunta: str) -> CompareResponse:
        """Misma pregunta, misma preparación (y mismo cálculo), redactada sin y con few-shot. Sin memoria.

        Ignora FEWSHOT_ENABLED: siempre compara las dos variantes. Los errores se propagan como ErrorEtapa.
        """
        traza = self._nueva_traza(pregunta, "fewshot-compare")  # solo para medir; no se guarda
        prep = self._preparar(pregunta, traza)

        if prep.decision.accion == Accion.RAG:
            ejemplos = self._seleccionar(pregunta, prep.clasificacion.tipo, traza)

            def redactar(ej: Sequence[EjemploFewShot]) -> tuple[str, list[Fuente]]:
                return self._redactar_rag(pregunta, prep.fragmentos, [], ej, traza)

        elif prep.decision.accion == Accion.TOOL and (calculo := self._calcular(pregunta, traza)):
            ejemplos = self._seleccionar(pregunta, TipoPregunta.CALCULO, traza)

            def redactar(ej: Sequence[EjemploFewShot]) -> tuple[str, list[Fuente]]:
                return self._redactar_tool(pregunta, calculo, [], ej, traza), [FUENTE_HERRAMIENTA]

        else:
            # DIRECTO, ACLARAR o TOOL sin topología: respuesta fija, el few-shot no interviene.
            texto, fuentes, _ = self._respuesta_fija(prep)
            fija = Variante(respuesta=texto, fuentes=fuentes, latencia_ms=0)
            return CompareResponse(
                pregunta=pregunta, clasificacion=prep.clasificacion, decision=prep.decision, sin_fewshot=fija, con_fewshot=fija
            )

        variantes = []
        for ej in ([], ejemplos):
            inicio = time.perf_counter()
            respuesta, fuentes = redactar(ej)
            variantes.append(
                Variante(respuesta=respuesta, fuentes=fuentes, fewshot_ids=[e.id for e in ej], latencia_ms=_ms(inicio))
            )
        return CompareResponse(
            pregunta=pregunta,
            clasificacion=prep.clasificacion,
            decision=prep.decision,
            sin_fewshot=variantes[0],
            con_fewshot=variantes[1],
        )

    # ---------------------------------------------------------------- flujo

    def _procesar(self, req: ChatRequest, traza: Traza) -> tuple[str, list[Fuente], Accion]:
        historial = self._memoria.historial(req.chat_id)
        prep = self._preparar(req.texto, traza)

        if prep.decision.accion == Accion.RAG:
            ejemplos = self._ejemplos_opcionales(req.texto, prep.clasificacion.tipo, traza)
            respuesta, fuentes = self._redactar_rag(req.texto, prep.fragmentos, historial, ejemplos, traza)
            return respuesta, fuentes, Accion.RAG

        if prep.decision.accion == Accion.TOOL:
            calculo = self._calcular(req.texto, traza)
            if calculo is None:
                return MENSAJE_ACLARAR_TOPOLOGIA, [], Accion.ACLARAR
            ejemplos = self._ejemplos_opcionales(req.texto, TipoPregunta.CALCULO, traza)
            respuesta = self._redactar_tool(req.texto, calculo, historial, ejemplos, traza)
            return respuesta, [FUENTE_HERRAMIENTA], Accion.TOOL

        return self._respuesta_fija(prep)

    def _preparar(self, texto: str, traza: Traza) -> Preparacion:
        """clasificar -> recuperar (solo tipos RAG) -> decidir."""
        with self._etapa("clasificar", traza):
            clasificacion = self._classifier.clasificar(texto)
        traza.clasificacion = clasificacion

        fragmentos: list[Fragmento] = []
        if clasificacion.tipo in TIPOS_RAG:
            with self._etapa("recuperar", traza):
                fragmentos = [f for f in self._retriever.search(texto) if f.score >= self._min_score]
            traza.fragmentos = [FragmentoTraza.de(f) for f in fragmentos]

        with self._etapa("decidir", traza):
            decision = decidir(clasificacion, supera_umbral(fragmentos, self._min_score))
        traza.decision = decision
        return Preparacion(clasificacion, fragmentos, decision)

    def _respuesta_fija(self, prep: Preparacion) -> tuple[str, list[Fuente], Accion]:
        """DIRECTO (R2 presentación, R5 no está en el corpus) y ACLARAR (R3), sin LLM."""
        if prep.decision.accion == Accion.DIRECTO:
            texto = MENSAJE_NO_CORPUS if prep.decision.regla == "R5" else MENSAJE_PRESENTACION
            return texto, [], Accion.DIRECTO
        if prep.decision.accion == Accion.TOOL:  # solo llega aquí desde comparar() sin topología
            return MENSAJE_ACLARAR_TOPOLOGIA, [], Accion.ACLARAR
        return mensaje_aclarar(prep.clasificacion.tipo), [], Accion.ACLARAR

    def _calcular(self, texto: str, traza: Traza) -> Calculo | None:
        """extraer -> calcular. None si no se pudo extraer la topología."""
        with self._etapa("extraer", traza):
            topologia = self._extractor.extraer_topologia(texto)
        if topologia is None:
            return None
        traza.tool_input = topologia.model_dump(exclude_none=True)

        with self._etapa("calcular", traza):
            resultado = self._availability.calcular(topologia)
        traza.tool_output = resultado.model_dump()
        return Calculo(topologia, resultado)

    # ---------------------------------------------------------------- few-shot

    def _seleccionar(self, texto: str, tipo: TipoPregunta, traza: Traza) -> list[EjemploFewShot]:
        with self._etapa("fewshot", traza):
            seleccion = self._selector.seleccionar(texto, tipo)
        traza.fewshot_ids = seleccion.ids
        return seleccion.ejemplos

    def _ejemplos_opcionales(self, texto: str, tipo: TipoPregunta, traza: Traza) -> list[EjemploFewShot]:
        """Ejemplos si FEWSHOT_ENABLED; si la selección falla, se registra y se sigue sin ejemplos."""
        if not self._fewshot_enabled:
            return []
        try:
            return self._seleccionar(texto, tipo, traza)
        except ErrorEtapa as exc:
            logger.warning("Few-shot no disponible (traza %s): %s", traza.traza_id, exc)
            traza.error = f"{exc} (se redactó sin ejemplos)"
            return []

    # ---------------------------------------------------------------- redacción

    def _redactar_rag(
        self,
        texto: str,
        fragmentos: list[Fragmento],
        historial: list[Interaccion],
        ejemplos: Sequence[EjemploFewShot],
        traza: Traza,
    ) -> tuple[str, list[Fuente]]:
        with self._etapa("redactar", traza):
            mensajes = build_rag_mensajes(_con_historial(texto, historial), fragmentos, ejemplos)
            respuesta = self._llm.generar(SYSTEM_PROMPT_RAG, mensajes)
        return respuesta, fuentes_citadas(respuesta, fragmentos)

    def _redactar_tool(
        self,
        texto: str,
        calculo: Calculo,
        historial: list[Interaccion],
        ejemplos: Sequence[EjemploFewShot],
        traza: Traza,
    ) -> str:
        with self._etapa("redactar", traza):
            mensajes = mensajes_fewshot(ejemplos) + _mensajes_herramienta(texto, calculo, historial)
            return self._llm.generar(SYSTEM_PROMPT_HERRAMIENTA, mensajes, temperatura=0.0)

    # ---------------------------------------------------------------- utilidades

    def _nueva_traza(self, texto: str, chat_id: str) -> Traza:
        return Traza(
            traza_id=TraceStore.nuevo_id(),
            timestamp=datetime.now(timezone.utc),
            pregunta=texto,
            chat_id=chat_id,
            modelo=self._llm.modelo,
        )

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
    """Para RAG: el historial va delante de la pregunta, marcado como no-fuente."""
    if not historial:
        return texto
    previa = "\n".join(f"Usuario: {i.pregunta}\nAsistente: {_recortar(i.respuesta)}" for i in historial)
    return (
        "Conversación previa (solo para entender a qué se refiere la pregunta; NO es una fuente):\n"
        f"{previa}\n\nPregunta actual: {texto}"
    )


def _mensajes_herramienta(texto: str, calculo: Calculo, historial: list[Interaccion]) -> list[dict[str, str]]:
    """Para TOOL: el historial como turnos reales y, al final, la pregunta con los JSON de la herramienta."""
    mensajes: list[dict[str, str]] = []
    for i in historial:
        mensajes += [{"role": "user", "content": i.pregunta}, {"role": "assistant", "content": _recortar(i.respuesta)}]
    contenido = (
        f"Pregunta: {texto}\n\n"
        f"Topología interpretada:\n{calculo.topologia.model_dump_json(exclude_none=True)}\n\n"
        f"resultado:\n{json.dumps(calculo.resultado.model_dump(), ensure_ascii=False)}"
    )
    return [*mensajes, {"role": "user", "content": contenido}]
