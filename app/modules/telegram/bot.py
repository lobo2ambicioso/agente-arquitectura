"""Construcción y arranque del bot de Telegram (long polling, sin webhook)."""

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from app.modules.chat.service import ChatService
from app.modules.telegram import handlers


def build_application(token: str, chat_service: ChatService) -> Application:
    """Crea la Application, guarda ChatService en bot_data y registra los handlers."""
    application = Application.builder().token(token).build()
    application.bot_data[handlers.CHAT_SERVICE_KEY] = chat_service

    application.add_handler(CommandHandler("start", handlers.start))
    application.add_handler(CommandHandler("help", handlers.help_command))
    application.add_handler(CommandHandler("reset", handlers.reset))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handlers.texto))
    application.add_error_handler(handlers.error_handler)
    return application


def run_polling(application: Application) -> None:
    """Arranca el long polling (bloqueante) descartando updates pendientes del arranque."""
    application.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)
