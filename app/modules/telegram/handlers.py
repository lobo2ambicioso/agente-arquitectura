"""Handlers de comandos y mensajes de Telegram."""

import asyncio
import logging
import traceback

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from app.modules.chat.schemas import ChatRequest
from app.modules.chat.service import ChatService
from app.modules.telegram.formatter import formatear_respuesta

logger = logging.getLogger(__name__)

MENSAJE_START = "Hola, soy el agente de Arquitectura de Software"
MENSAJE_EN_CONSTRUCCION = "⚙️ Agente en construcción: este módulo aún no está implementado."
MENSAJE_ERROR = "❌ Ocurrió un error procesando tu pregunta."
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

    Errores: NotImplementedError -> aviso "en construcción" y log de la función que falta;
    cualquier otra excepción -> mensaje genérico y logger.exception con el traceback.
    """
    message = update.effective_message
    chat = update.effective_chat
    if message is None or chat is None or not message.text:
        return

    await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)

    try:
        service: ChatService = context.bot_data[CHAT_SERVICE_KEY]
        req = ChatRequest(chat_id=str(chat.id), texto=message.text)
        respuesta = await asyncio.to_thread(service.responder, req)
        salida = formatear_respuesta(respuesta)
    except NotImplementedError as exc:
        logger.warning("Funcionalidad no implementada: %s", _origen(exc))
        await message.reply_text(MENSAJE_EN_CONSTRUCCION)
        return
    except Exception:
        logger.exception("Error procesando mensaje del chat %s", chat.id)
        await message.reply_text(MENSAJE_ERROR)
        return

    await message.reply_text(salida)


def _origen(exc: BaseException) -> str:
    """Devuelve 'modulo.funcion' del frame más interno del traceback de exc."""
    frames = list(traceback.walk_tb(exc.__traceback__))
    if not frames:
        return "desconocido"
    frame = frames[-1][0]
    modulo = frame.f_globals.get("__name__", "?")
    funcion = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
    return f"{modulo}.{funcion}"


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Registrará la excepción y enviará un mensaje de error genérico al usuario."""
    raise NotImplementedError


def get_chat_service(context: ContextTypes.DEFAULT_TYPE) -> ChatService:
    """Recuperará el ChatService de context.bot_data."""
    raise NotImplementedError
