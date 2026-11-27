"""DTOs de trazas de ejecución."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.modules.agent.schemas import Clasificacion, Decision
from app.modules.rag.schemas import Fragmento


class FragmentoTraza(BaseModel):
    """Lo mínimo de un fragmento para auditar la recuperación (sin el texto)."""

    documento: str
    seccion_pagina: str
    score: float

    @classmethod
    def de(cls, fragmento: Fragmento) -> "FragmentoTraza":
        return cls(documento=fragmento.documento, seccion_pagina=fragmento.seccion_pagina, score=fragmento.score)


class Traza(BaseModel):
    """Registro completo de una interacción para auditoría y evaluación."""

    traza_id: str
    timestamp: datetime
    pregunta: str
    chat_id: str | None = None
    clasificacion: Clasificacion | None = None
    decision: Decision | None = None
    fragmentos: list[FragmentoTraza] = Field(default_factory=list)
    fewshot_enabled: bool = False
    fewshot_ids: list[str] = Field(default_factory=list)
    tool_input: dict | None = None
    tool_output: dict | None = None
    respuesta: str | None = None
    modelo: str | None = None
    latencias_ms: dict[str, int] = Field(default_factory=dict, description="Por etapa: clasificar, recuperar, ...")
    error: str | None = None
