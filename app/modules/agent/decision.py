"""Lógica de decisión escrita a mano (sin agentes prefabricados de LangChain)."""

from enum import Enum

from app.modules.agent.classifier import TipoPregunta


class Accion(str, Enum):
    """Acción que ejecutará el agente para responder."""

    RAG = "rag"
    TOOL = "tool"
    DIRECTO = "directo"


def decidir(tipo: TipoPregunta, texto: str) -> Accion:
    """Decidirá la acción a partir del tipo de pregunta y del texto.

    Reglas previstas (ver ADR-003):
    - CALCULO -> TOOL (si se pueden extraer parámetros numéricos), si no RAG.
    - CONCEPTUAL / PATRON / TRADEOFF -> RAG.
    - DIRECTO -> DIRECTO.
    """
    raise NotImplementedError
