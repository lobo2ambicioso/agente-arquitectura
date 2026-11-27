"""Formateo de ChatResponse a mensajes de Telegram."""

from app.modules.chat.schemas import ChatResponse
from app.modules.rag.schemas import Fragmento

LIMITE_TELEGRAM = 4096
"""Longitud máxima de un mensaje de texto en Telegram."""


def formatear_fuentes(fuentes: list[Fragmento]) -> str:
    """Devolverá un bloque "Fuentes:" con documento y sección/página, sin duplicados."""
    raise NotImplementedError


def formatear_respuesta(respuesta: ChatResponse) -> str:
    """Devolverá el texto de la respuesta con las fuentes al final (escapado para el parse_mode elegido)."""
    raise NotImplementedError


def dividir_mensaje(texto: str, limite: int = LIMITE_TELEGRAM) -> list[str]:
    """Partirá el texto en trozos <= limite respetando saltos de párrafo."""
    raise NotImplementedError
