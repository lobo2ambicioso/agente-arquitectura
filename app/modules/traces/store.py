"""Persistencia de trazas en JSONL: un fichero por día (AAAA-MM-DD.jsonl), una traza por línea."""

import threading
import uuid
from pathlib import Path

from app.modules.traces.schemas import Traza


class TraceStore:
    """Almacén append-only de trazas en <directorio>/AAAA-MM-DD.jsonl."""

    def __init__(self, directorio: Path) -> None:
        self._dir = Path(directorio)
        self._lock = threading.Lock()  # FastAPI ejecuta los endpoints síncronos en varios hilos

    @staticmethod
    def nuevo_id() -> str:
        """Identificador único de traza (uuid4 en hex)."""
        return uuid.uuid4().hex

    def ruta(self, traza: Traza) -> Path:
        """Fichero del día de la traza (según su timestamp)."""
        return self._dir / f"{traza.timestamp:%Y-%m-%d}.jsonl"

    def guardar(self, traza: Traza) -> Path:
        """Añade la traza como una línea JSON al fichero de su día y devuelve la ruta."""
        ruta = self.ruta(traza)
        linea = traza.model_dump_json() + "\n"
        with self._lock:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            with ruta.open("a", encoding="utf-8") as f:
                f.write(linea)
        return ruta

    def leer(self, limite: int | None = None) -> list[Traza]:
        """Trazas de todos los días en orden cronológico; las últimas `limite` si se indica."""
        trazas = [
            Traza.model_validate_json(linea)
            for fichero in sorted(self._dir.glob("*.jsonl"))
            for linea in fichero.read_text(encoding="utf-8").splitlines()
            if linea.strip()
        ]
        return trazas if limite is None else trazas[-limite:]
