"""Logger estructurado en formato JSON."""

import logging


class JsonFormatter(logging.Formatter):
    """Formatter que serializa cada LogRecord como una línea JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Convertirá el registro en JSON (timestamp, nivel, logger, mensaje, extra, traza_id)."""
        raise NotImplementedError


def setup_logging(level: str = "INFO") -> None:
    """Configurará el logger raíz con JsonFormatter y el nivel indicado."""
    raise NotImplementedError


def get_logger(name: str) -> logging.Logger:
    """Devolverá un logger con nombre ya configurado para salida JSON."""
    raise NotImplementedError
