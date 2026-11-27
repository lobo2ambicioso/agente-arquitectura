"""DTOs de trazas de ejecución."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.modules.agent.classifier import TipoPregunta
from app.modules.agent.decision import Accion
from app.modules.rag.schemas import Fragmento


class Traza(BaseModel):
    """Registro completo de una interacción para auditoría y evaluación."""

    traza_id: str
    timestamp: datetime
    chat_id: str
    texto: str
    tipo: TipoPregunta | None = None
    accion: Accion | None = None
    fragmentos: list[Fragmento] = Field(default_factory=list)
    fewshot_ids: list[str] = Field(default_factory=list)
    tool_input: dict | None = None
    tool_output: dict | None = None
    respuesta: str | None = None
    modelo: str | None = None
    latencia_ms: float | None = None
    error: str | None = None
