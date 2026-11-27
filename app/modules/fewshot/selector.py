"""Selección dinámica de ejemplos few-shot desde el banco YAML."""

from pathlib import Path

from pydantic import BaseModel

from app.modules.agent.classifier import TipoPregunta
from app.modules.embeddings.client import EmbeddingsClient


class EjemploFewShot(BaseModel):
    """Ejemplo del banco few-shot."""

    id: str
    tipo: TipoPregunta
    pregunta: str
    contexto: str
    respuesta_esperada: str


class FewShotSelector:
    """Carga el banco y elige los ejemplos más relevantes para una pregunta."""

    def __init__(self, bank_dir: Path, embeddings: EmbeddingsClient) -> None:
        """Guardará la ruta del banco y el cliente de embeddings; la carga será perezosa."""
        pass

    def cargar_banco(self) -> dict[TipoPregunta, list[EjemploFewShot]]:
        """Leerá los YAML del banco y los agrupará por tipo."""
        raise NotImplementedError

    def seleccionar(self, tipo: TipoPregunta, texto: str, k: int = 2) -> list[EjemploFewShot]:
        """Devolverá los k ejemplos del tipo más similares al texto (similitud por embeddings)."""
        raise NotImplementedError

    def formatear(self, ejemplos: list[EjemploFewShot]) -> str:
        """Renderizará los ejemplos con FEWSHOT_BLOCK para insertarlos en el prompt."""
        raise NotImplementedError
