"""DTOs del módulo chat (contrato HTTP y del bot)."""

from pydantic import BaseModel, Field

from app.modules.agent.decision import Accion
from app.modules.rag.schemas import Fragmento


class ChatRequest(BaseModel):
    """Mensaje entrante (bot de Telegram o cliente HTTP)."""

    chat_id: str = Field(..., description="Identificador del chat de Telegram")
    texto: str = Field(..., min_length=1, description="Texto del usuario")


class ChatResponse(BaseModel):
    """Respuesta del agente."""

    respuesta: str
    fuentes: list[Fragmento] = Field(default_factory=list)
    accion: Accion
    traza_id: str
