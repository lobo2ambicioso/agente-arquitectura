"""DTOs del módulo chat (contrato HTTP y del bot)."""

from pydantic import BaseModel, Field

from app.modules.agent.schemas import Accion
from app.modules.llm.schemas import Fuente

FUENTE_HERRAMIENTA = Fuente(documento="Herramienta de disponibilidad", seccion_pagina="cálculo")


class ChatRequest(BaseModel):
    """Mensaje entrante (bot de Telegram o cliente HTTP)."""

    chat_id: str = Field(..., description="Identificador del chat de Telegram")
    texto: str = Field(..., min_length=1, description="Texto del usuario")


class ChatResponse(BaseModel):
    """Respuesta del agente."""

    respuesta: str
    fuentes: list[Fuente] = Field(default_factory=list)
    accion: Accion
    traza_id: str
