"""Handlers de comandos y mensajes de Telegram."""

from telegram import Update
from telegram.ext import ContextTypes

from app.modules.chat.service import ChatService

MENSAJE_START = "Hola, soy el agente de Arquitectura de Software"
MENSAJE_HELP = ""
"""Texto de ayuda (pendiente de redactar)."""

CHAT_SERVICE_KEY = "chat_service"
"""Clave de context.bot_data donde bot.py guarda la instancia de ChatService."""


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start: saludo inicial (FUNCIONAL)."""
    if update.effective_message is not None:
        await update.effective_message.reply_text(MENSAJE_START)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/help: explicará qué tipos de pregunta acepta el agente, con ejemplos."""
    raise NotImplementedError


async def texto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Mensaje de texto libre.

    1. Enviará ChatAction.TYPING al chat.
    2. Construirá ChatRequest(chat_id, texto) y llamará a ChatService.responder
       en un hilo (asyncio.to_thread), ya que el servicio es síncrono.
    3. Responderá con formatter.formatear_respuesta (respuesta + fuentes), dividiendo si excede el límite.
    """
    raise NotImplementedError


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Registrará la excepción y enviará un mensaje de error genérico al usuario."""
    raise NotImplementedError


def get_chat_service(context: ContextTypes.DEFAULT_TYPE) -> ChatService:
    """Recuperará el ChatService de context.bot_data."""
    raise NotImplementedError
