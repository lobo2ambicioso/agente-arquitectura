"""Punto de entrada del bot de Telegram: `python -m app.bot_main`."""

import logging
import sys

from app.core.config import get_settings
from app.core.deps import build_chat_service
from app.modules.telegram.bot import build_application, run_polling


def main() -> None:
    """Lee la configuración, compone ChatService en proceso y arranca el long polling."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # httpx registra en INFO la URL de cada petición, y las de Telegram llevan el token: /bot<TOKEN>/getMe.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    if settings.telegram_bot_token is None or not settings.telegram_bot_token.get_secret_value():
        sys.exit("TELEGRAM_BOT_TOKEN no está definido (revisa .env)")

    application = build_application(settings.telegram_bot_token.get_secret_value(), build_chat_service(settings))
    logging.getLogger(__name__).info("Bot iniciado (long polling)")
    run_polling(application)


if __name__ == "__main__":
    main()
