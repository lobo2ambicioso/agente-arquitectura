import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.constants import ChatAction

from app.modules.telegram.handlers import (
    CHAT_SERVICE_KEY,
    MENSAJE_EN_CONSTRUCCION,
    MENSAJE_ERROR,
    texto,
)


def _mocks(responder_side_effect: BaseException) -> tuple[MagicMock, MagicMock]:
    update = MagicMock()
    update.effective_chat.id = 42
    update.effective_message.text = "¿Qué es un circuit breaker?"
    update.effective_message.reply_text = AsyncMock()

    service = MagicMock()
    service.responder.side_effect = responder_side_effect

    context = MagicMock()
    context.bot.send_chat_action = AsyncMock()
    context.bot_data = {CHAT_SERVICE_KEY: service}
    return update, context


def _stub_no_implementado() -> None:
    raise NotImplementedError


def test_texto_no_implementado(caplog: pytest.LogCaptureFixture) -> None:
    try:
        _stub_no_implementado()
    except NotImplementedError as e:
        exc = e
    update, context = _mocks(exc)

    with caplog.at_level(logging.WARNING, logger="app.modules.telegram.handlers"):
        asyncio.run(texto(update, context))

    context.bot.send_chat_action.assert_awaited_once_with(chat_id=42, action=ChatAction.TYPING)
    update.effective_message.reply_text.assert_awaited_once_with(MENSAJE_EN_CONSTRUCCION)
    assert "test_telegram_handlers._stub_no_implementado" in caplog.text


def test_texto_error_generico(caplog: pytest.LogCaptureFixture) -> None:
    update, context = _mocks(RuntimeError("fallo de qdrant"))

    with caplog.at_level(logging.ERROR, logger="app.modules.telegram.handlers"):
        asyncio.run(texto(update, context))

    context.bot.send_chat_action.assert_awaited_once_with(chat_id=42, action=ChatAction.TYPING)
    update.effective_message.reply_text.assert_awaited_once_with(MENSAJE_ERROR)
    registro = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert registro.exc_info is not None
    assert "fallo de qdrant" in caplog.text
