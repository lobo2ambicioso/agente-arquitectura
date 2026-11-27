import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.constants import ChatAction, ParseMode

from app.modules.agent.schemas import Accion
from app.modules.chat.prompts import MENSAJE_HELP, MENSAJE_RESET
from app.modules.chat.schemas import ChatResponse
from app.modules.telegram.handlers import CHAT_SERVICE_KEY, MENSAJE_ERROR, error_handler, help_command, reset, texto


def _mocks(responder_side_effect: BaseException | None = None, respuesta: ChatResponse | None = None):
    update = MagicMock()
    update.effective_chat.id = 42
    update.effective_message.text = "¿Qué es un circuit breaker?"
    update.effective_message.reply_text = AsyncMock()

    service = MagicMock()
    if responder_side_effect:
        service.responder.side_effect = responder_side_effect
    else:
        service.responder.return_value = respuesta

    context = MagicMock()
    context.bot.send_chat_action = AsyncMock()
    context.bot_data = {CHAT_SERVICE_KEY: service}
    return update, context, service


def test_texto_ok_envia_html() -> None:
    respuesta = ChatResponse(respuesta="A & B", fuentes=[], accion=Accion.DIRECTO, traza_id="abcdef0123456789")
    update, context, service = _mocks(respuesta=respuesta)
    asyncio.run(texto(update, context))

    context.bot.send_chat_action.assert_awaited_once_with(chat_id=42, action=ChatAction.TYPING)
    req = service.responder.call_args.args[0]
    assert (req.chat_id, req.texto) == ("42", "¿Qué es un circuit breaker?")
    update.effective_message.reply_text.assert_awaited_once_with(
        "A &amp; B\n\n<i>id: abcdef01</i>", parse_mode=ParseMode.HTML
    )


def test_texto_largo_se_envia_en_varios_mensajes() -> None:
    respuesta = ChatResponse(respuesta="x" * 9000, fuentes=[], accion=Accion.DIRECTO, traza_id="abcdef0123456789")
    update, context, _ = _mocks(respuesta=respuesta)
    asyncio.run(texto(update, context))
    assert update.effective_message.reply_text.await_count == 3


@pytest.mark.parametrize("exc", [RuntimeError("fallo de qdrant"), NotImplementedError("pendiente")])
def test_texto_error_generico(caplog: pytest.LogCaptureFixture, exc: BaseException) -> None:
    update, context, _ = _mocks(exc)

    with caplog.at_level(logging.ERROR, logger="app.modules.telegram.handlers"):
        asyncio.run(texto(update, context))

    context.bot.send_chat_action.assert_awaited_once_with(chat_id=42, action=ChatAction.TYPING)
    update.effective_message.reply_text.assert_awaited_once_with(MENSAJE_ERROR)
    registro = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert registro.exc_info is not None
    assert str(exc) in caplog.text


def test_help_y_reset() -> None:
    update, context, service = _mocks()
    asyncio.run(help_command(update, context))
    update.effective_message.reply_text.assert_awaited_with(MENSAJE_HELP)
    assert "Cálculo de disponibilidad" in MENSAJE_HELP and "/reset" in MENSAJE_HELP

    asyncio.run(reset(update, context))
    service.reset.assert_called_once_with("42")
    update.effective_message.reply_text.assert_awaited_with(MENSAJE_RESET)


def test_error_handler_loguea_y_avisa(caplog: pytest.LogCaptureFixture) -> None:
    from telegram import Update

    update = MagicMock(spec=Update)
    update.effective_message.reply_text = AsyncMock()
    context = MagicMock()
    context.error = RuntimeError("boom")
    with caplog.at_level(logging.ERROR, logger="app.modules.telegram.handlers"):
        asyncio.run(error_handler(update, context))
    update.effective_message.reply_text.assert_awaited_once_with(MENSAJE_ERROR)
    assert "boom" in caplog.text
