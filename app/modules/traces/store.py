"""Persistencia de trazas en un fichero JSONL (una traza por línea)."""

from pathlib import Path

from app.modules.traces.schemas import Traza


class TraceStore:
    """Almacén append-only de trazas en JSONL."""

    def __init__(self, path: Path) -> None:
        """Guardará la ruta del fichero JSONL."""
        pass

    @staticmethod
    def nuevo_id() -> str:
        """Generará un identificador único de traza (uuid4)."""
        raise NotImplementedError

    def guardar(self, traza: Traza) -> None:
        """Añadirá la traza serializada como una línea JSON al fichero."""
        raise NotImplementedError

    def leer(self, limite: int | None = None) -> list[Traza]:
        """Leerá las últimas trazas (todas si limite es None)."""
        raise NotImplementedError
