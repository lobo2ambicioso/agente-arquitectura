"""Clasificación del tipo de pregunta del usuario."""

from enum import Enum

from app.modules.llm.client import LLMClient


class TipoPregunta(str, Enum):
    """Categorías de pregunta que maneja el agente."""

    CONCEPTUAL = "conceptual"
    PATRON = "patron"
    CALCULO = "calculo"
    TRADEOFF = "tradeoff"
    DIRECTO = "directo"


class Classifier:
    """Clasifica una pregunta en un TipoPregunta (reglas + LLM como respaldo)."""

    def __init__(self, llm: LLMClient) -> None:
        """Guardará el cliente LLM usado para la clasificación de respaldo."""
        pass

    def clasificar(self, texto: str) -> TipoPregunta:
        """Devolverá el tipo de pregunta: primero heurísticas, después LLM si hay ambigüedad."""
        raise NotImplementedError

    def _clasificar_por_reglas(self, texto: str) -> TipoPregunta | None:
        """Aplicará palabras clave/regex; devolverá None si no hay coincidencia clara."""
        raise NotImplementedError

    def _clasificar_por_llm(self, texto: str) -> TipoPregunta:
        """Pedirá al LLM la categoría y la validará contra el enum."""
        raise NotImplementedError
