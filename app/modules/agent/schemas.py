"""DTOs del agente: tipo de pregunta, clasificación y decisión."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from app.modules.rag.schemas import Fragmento
from app.modules.tools.schemas import AvailabilityRequest


class TipoPregunta(str, Enum):
    """Categorías de pregunta que maneja el agente (los valores coinciden con el banco few-shot)."""

    CONCEPTUAL = "conceptual"
    PATRON = "patron"
    CALCULO = "calculo"
    TRADEOFF = "tradeoff"
    DIRECTO = "directo"


class Clasificacion(BaseModel):
    """Resultado del clasificador."""

    tipo: TipoPregunta
    confianza: float = Field(..., ge=0.0, le=1.0)
    razon: str
    origen: Literal["llm", "reglas"]


class Accion(str, Enum):
    """Acción que ejecutará el agente para responder."""

    RAG = "rag"
    TOOL = "tool"
    DIRECTO = "directo"
    ACLARAR = "aclarar"


class Decision(BaseModel):
    """Acción elegida, por qué, y qué regla (R1..R5) la produjo."""

    accion: Accion
    motivo: str
    regla: str


class AgentDebugRequest(BaseModel):
    """Petición de POST /agent/debug."""

    texto: str = Field(..., min_length=1)


class AgentDebugResponse(BaseModel):
    """Clasificación, decisión y (si es CALCULO) topología extraída. Sin respuesta final."""

    clasificacion: Clasificacion
    decision: Decision
    topologia: AvailabilityRequest | None = None
    fragmentos: list[Fragmento] = Field(default_factory=list)
    latencias_ms: dict[str, int] = Field(default_factory=dict)
    traza_id: str
