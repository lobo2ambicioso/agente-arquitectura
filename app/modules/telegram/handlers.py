"""Handlers de comandos y mensajes de Telegram."""

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import ContextTypes

from app.modules.chat.prompts import MENSAJE_ERROR as MENSAJE_ERROR_CHAT
from app.modules.chat.prompts import MENSAJE_HELP, MENSAJE_PRESENTACION, MENSAJE_RESET
from app.modules.chat.schemas import ChatRequest
from app.modules.chat.service import ChatService
from app.modules.telegram.formatter import dividir_mensaje, formatear_respuesta

logger = logging.getLogger(__name__)

MENSAJE_START = MENSAJE_PRESENTACION
MENSAJE_ERROR = MENSAJE_ERROR_CHAT

CHAT_SERVICE_KEY = "chat_service"
"""Clave de context.bot_data donde bot.py guarda la instancia de ChatService."""


def get_chat_service(context: ContextTypes.DEFAULT_TYPE) -> ChatService:
    """ChatService guardado por bot.py en context.bot_data."""
    return context.bot_data[CHAT_SERVICE_KEY]


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start: presentación."""
    if update.effective_message is not None:
        await update.effective_message.reply_text(MENSAJE_START)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/help: ejemplos por tipo de pregunta."""
    if update.effective_message is not None:
        await update.effective_message.reply_text(MENSAJE_HELP)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/reset: borra la memoria corta del chat."""
    if update.effective_message is None or update.effective_chat is None:
        return
    get_chat_service(context).reset(str(update.effective_chat.id))
    await update.effective_message.reply_text(MENSAJE_RESET)


async def texto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Texto libre: TYPING -> ChatService.responder (en un hilo) -> formatter -> uno o más mensajes HTML."""
    message = update.effective_message
    chat = update.effective_chat
    if message is None or chat is None or not message.text:
        return

    await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)

    try:
        req = ChatRequest(chat_id=str(chat.id), texto=message.text)
        respuesta = await asyncio.to_thread(get_chat_service(context).responder, req)
        trozos = dividir_mensaje(formatear_respuesta(respuesta))
    except Exception:
        # ChatService ya captura los errores de sus etapas; esto cubre fallos fuera de él.
        logger.exception("Error procesando mensaje del chat %s", chat.id)
        await message.reply_text(MENSAJE_ERROR)
        return

    for trozo in trozos:
        await message.reply_text(trozo, parse_mode=ParseMode.HTML)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Errores no capturados en cualquier handler: log con traceback y mensaje genérico."""
    logger.error("Error no capturado en un handler", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message is not None:
        try:
            await update.effective_message.reply_text(MENSAJE_ERROR)
        except Exception:
            logger.exception("No se pudo enviar el mensaje de error")
