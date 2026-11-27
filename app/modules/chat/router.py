"""Controller del chat (entrada HTTP)."""

from fastapi import APIRouter, Depends

from app.core.deps import get_chat_service
from app.modules.chat.schemas import ChatRequest, ChatResponse
from app.modules.chat.service import ChatService

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, service: ChatService = Depends(get_chat_service)) -> ChatResponse:
    """Procesa un mensaje y devuelve la respuesta del agente."""
    return service.responder(req)
