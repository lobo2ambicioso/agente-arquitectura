import asyncio
from unittest.mock import AsyncMock, MagicMock

from app.modules.telegram.bot import build_application
from app.modules.telegram.handlers import CHAT_SERVICE_KEY, MENSAJE_START, start


def test_start_responde_saludo() -> None:
    update = MagicMock()
    update.effective_message.reply_text = AsyncMock()
    asyncio.run(start(update, MagicMock()))
    update.effective_message.reply_text.assert_awaited_once_with(MENSAJE_START)


def test_build_application_registra_handlers() -> None:
    service = MagicMock()
    application = build_application("123456:TEST-TOKEN", service)
    assert application.bot_data[CHAT_SERVICE_KEY] is service
    comandos = {c for h in application.handlers[0] for c in getattr(h, "commands", ())}
    assert {"start", "help"} <= comandos
    assert len(application.handlers[0]) == 3
