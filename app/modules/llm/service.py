"""Generación de respuestas con contexto RAG y extracción de las fuentes citadas."""

import logging
import re
from collections.abc import Sequence

from app.modules.llm.client import LLMClient
from app.modules.llm.prompts import NO_ENCONTRADO, SYSTEM_PROMPT_RAG, build_rag_mensajes
from app.modules.llm.schemas import Fuente, InfoGeneracion, RespuestaRAG
from app.modules.rag.schemas import Fragmento

logger = logging.getLogger(__name__)

# [documento, ubicación] — admite varias citas separadas por ";" dentro de los mismos corchetes.
_CITA = re.compile(r"\[([^\[\]]+?,[^\[\]]+?)\]")


def _norm(texto: str) -> str:
    return " ".join(texto.split()).strip().lower()


def extraer_citas(respuesta: str) -> list[tuple[str, str]]:
    """Devuelve (documento, ubicación) por cada cita [documento, ubicación], en orden de aparición."""
    citas = []
    for grupo in _CITA.findall(respuesta):
        for parte in grupo.split(";"):
            documento, sep, ubicacion = parte.partition(",")
            if sep and documento.strip() and ubicacion.strip():
                citas.append((documento.strip(), ubicacion.strip()))
    return citas


def _coincide(ubicacion_citada: str, ubicacion_fragmento: str) -> bool:
    """'p. 3' coincide con 'p. 3' y con 'p. 3 · § Intro'."""
    citada = _norm(ubicacion_citada)
    partes = [_norm(p) for p in ubicacion_fragmento.split("·")]
    return citada == _norm(ubicacion_fragmento) or citada in partes


def fuentes_citadas(respuesta: str, fragmentos: Sequence[Fragmento]) -> list[Fuente]:
    """Fuentes de los fragmentos que la respuesta cita, sin duplicados; ignora citas inventadas."""
    fuentes: list[Fuente] = []
    vistas: set[tuple[str, str]] = set()
    for documento, ubicacion in extraer_citas(respuesta):
        encontrado = next(
            (
                f
                for f in fragmentos
                if _norm(f.documento) == _norm(documento) and _coincide(ubicacion, f.seccion_pagina)
            ),
            None,
        )
        if encontrado is None:
            logger.warning("Cita sin fragmento correspondiente: [%s, %s]", documento, ubicacion)
            continue
        clave = (encontrado.documento, encontrado.seccion_pagina)
        if clave not in vistas:
            vistas.add(clave)
            fuentes.append(Fuente(documento=encontrado.documento, seccion_pagina=encontrado.seccion_pagina))
    return fuentes


class AnswerService:
    """Responde una pregunta usando solo los fragmentos recuperados."""

    def __init__(self, llm_answer: LLMClient) -> None:
        self._llm = llm_answer

    @property
    def modelo(self) -> str:
        """Modelo LLM usado para responder."""
        return self._llm.modelo

    def responder_con_contexto(self, pregunta: str, fragmentos: Sequence[Fragmento]) -> RespuestaRAG:
        """Sin fragmentos devuelve NO_ENCONTRADO sin llamar al LLM."""
        if not fragmentos:
            return RespuestaRAG(respuesta=NO_ENCONTRADO, fuentes=[])
        generacion = self._llm.generar_detallado(SYSTEM_PROMPT_RAG, build_rag_mensajes(pregunta, fragmentos))
        respuesta = generacion.texto
        return RespuestaRAG(
            respuesta=respuesta,
            fuentes=fuentes_citadas(respuesta, fragmentos),
            generacion=InfoGeneracion(**generacion.model_dump(exclude={"texto"})),
        )
