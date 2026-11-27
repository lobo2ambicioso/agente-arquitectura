"""DTOs del módulo chat (contrato con n8n)."""

from pydantic import BaseModel, Field

from app.modules.agent.decision import Accion
from app.modules.rag.schemas import Fragmento


class ChatRequest(BaseModel):
    """Mensaje entrante desde n8n (Telegram)."""

    chat_id: str = Field(..., description="Identificador del chat de Telegram")
    texto: str = Field(..., min_length=1, description="Texto del usuario")


class ChatResponse(BaseModel):
    """Respuesta devuelta a n8n para enviar a Telegram."""

    respuesta: str
    fuentes: list[Fragmento] = Field(default_factory=list)
    accion: Accion
    traza_id: str
