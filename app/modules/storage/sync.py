"""Sincronización del corpus: bucket (R2 o mock) -> CORPUS_DIR -> Qdrant, solo lo que cambió.

Reglas:
- El manifiesto (data/sync_manifest.json, {nombre: etag}) recuerda qué archivos trajo la sync y con qué versión.
- Nuevo o etag distinto -> se descarga (a .tmp y rename atómico) y se reindexa ese documento.
- Está en el manifiesto pero ya no en el bucket -> se borra el archivo local y sus chunks de Qdrant.
- Los archivos de CORPUS_DIR que NO están en el manifiesto (puestos a mano) nunca se tocan.
- Solo .pdf y .md en la raíz del prefijo; el resto se ignora con aviso.
- Un fallo en un archivo se anota y no detiene a los demás; ese archivo se reintenta en la siguiente sync.
- Nunca corren dos sincronizaciones a la vez en el proceso (lock): la segunda devuelve estado "en_curso".
"""

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.modules.rag.ingest import Ingestor
from app.modules.storage.client import StorageClient
from app.modules.storage.schemas import Disparador, ObjetoRemoto, ResumenSync

logger = logging.getLogger(__name__)

EXTENSIONES = {".pdf", ".md"}

# Compartido por todas las instancias del proceso (FastAPI crea un SyncService por petición).
_LOCK = threading.Lock()


def sync_en_curso() -> bool:
    return _LOCK.locked()


def _ahora() -> datetime:
    return datetime.now(timezone.utc)


def _escribir_atomico(ruta: Path, texto: str) -> None:
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, ruta)


class SyncService:
    """Compara bucket vs manifiesto, descarga/borra lo necesario y reindexa por documento."""

    def __init__(self, settings: Settings, storage: StorageClient, ingestor: Ingestor) -> None:
        self._corpus = Path(settings.corpus_dir)
        self._manifiesto_path = Path(settings.sync_manifest_path)
        self._historial_path = Path(settings.sync_history_path)
        self._storage = storage
        self._ingestor = ingestor

    # ---------------------------------------------------------------- API

    def sincronizar(self, disparado_por: Disparador = "manual") -> ResumenSync:
        """Una sincronización completa; si ya hay otra en curso, no hace nada y lo indica."""
        if not _LOCK.acquire(blocking=False):
            logger.info("Sync (%s) omitida: ya hay una en curso", disparado_por)
            return ResumenSync(estado="en_curso", disparado_por=disparado_por, inicio=_ahora())
        try:
            resumen = self._sincronizar(disparado_por)
        finally:
            _LOCK.release()
        self._guardar_historial(resumen)
        logger.info(
            "Sync %s (%s): %d nuevos, %d actualizados, %d eliminados, %d sin cambios, %d ignorados, %d errores en %.2f s",
            resumen.estado, disparado_por, resumen.nuevos, resumen.actualizados, resumen.eliminados,
            resumen.sin_cambios, resumen.ignorados, len(resumen.errores), resumen.duracion_s,
        )
        return resumen

    def historial(self, limite: int = 10) -> list[ResumenSync]:
        """Las últimas `limite` sincronizaciones, de la más reciente a la más antigua."""
        if not self._historial_path.is_file():
            return []
        lineas = [linea for linea in self._historial_path.read_text(encoding="utf-8").splitlines() if linea.strip()]
        return [ResumenSync.model_validate_json(linea) for linea in reversed(lineas[-limite:])]

    def ultima(self) -> ResumenSync | None:
        historial = self.historial(1)
        return historial[0] if historial else None

    def remoto(self) -> list[ObjetoRemoto]:
        return self._storage.listar()

    # ---------------------------------------------------------------- flujo

    def _sincronizar(self, disparado_por: Disparador) -> ResumenSync:
        inicio, t0 = _ahora(), time.perf_counter()
        r = ResumenSync(estado="ok", disparado_por=disparado_por, inicio=inicio)
        archivos: dict[str, list[str]] = {k: [] for k in ("nuevos", "actualizados", "eliminados", "ignorados")}

        try:
            remoto = self._storage.listar()
            self._corpus.mkdir(parents=True, exist_ok=True)
            self._ingestor.asegurar_coleccion()
        except Exception as exc:  # sin listado o sin Qdrant no se puede hacer nada
            logger.exception("Sync abortada")
            r.estado, r.errores = "error", [f"{type(exc).__name__}: {exc}"]
            return self._cerrar(r, archivos, t0)

        manifiesto = self._leer_manifiesto()
        validos: dict[str, ObjetoRemoto] = {}
        for obj in remoto:
            if "/" in obj.nombre or Path(obj.nombre).suffix.lower() not in EXTENSIONES:
                logger.warning("Sync: se ignora '%s' (solo .pdf y .md en la raíz del prefijo)", obj.nombre)
                archivos["ignorados"].append(obj.nombre)
            else:
                validos[obj.nombre] = obj

        # 1) nuevos y actualizados
        for nombre, obj in sorted(validos.items()):
            local = self._corpus / nombre
            if manifiesto.get(nombre) == obj.etag and local.is_file():
                r.sin_cambios += 1
                continue
            categoria = "actualizados" if nombre in manifiesto else "nuevos"
            tmp = local.with_name(local.name + ".tmp")
            try:
                self._storage.descargar(nombre, tmp)
                os.replace(tmp, local)  # atómico: nunca queda un PDF a medias en corpus/
                self._ingestor.ingestar_archivo(local)
            except Exception as exc:
                logger.exception("Sync: fallo con '%s'", nombre)
                r.errores.append(f"{nombre}: {type(exc).__name__}: {exc}")
                tmp.unlink(missing_ok=True)
                continue
            manifiesto[nombre] = obj.etag
            self._guardar_manifiesto(manifiesto)  # tras cada archivo: un corte no obliga a repetir todo
            archivos[categoria].append(nombre)

        # 2) eliminados: estaban sincronizados y ya no están en el bucket
        for nombre in sorted(set(manifiesto) - set(validos)):
            try:
                (self._corpus / nombre).unlink(missing_ok=True)
                self._ingestor.eliminar_documento(nombre)
            except Exception as exc:
                logger.exception("Sync: fallo eliminando '%s'", nombre)
                r.errores.append(f"{nombre}: {type(exc).__name__}: {exc}")
                continue
            del manifiesto[nombre]
            self._guardar_manifiesto(manifiesto)
            archivos["eliminados"].append(nombre)

        if r.errores:
            r.estado = "con_errores"
        return self._cerrar(r, archivos, t0)

    @staticmethod
    def _cerrar(r: ResumenSync, archivos: dict[str, list[str]], t0: float) -> ResumenSync:
        r.nuevos, r.actualizados = len(archivos["nuevos"]), len(archivos["actualizados"])
        r.eliminados, r.ignorados = len(archivos["eliminados"]), len(archivos["ignorados"])
        r.archivos = {k: v for k, v in archivos.items() if v}
        r.fin = _ahora()
        r.duracion_s = round(time.perf_counter() - t0, 2)
        return r

    # ---------------------------------------------------------------- persistencia

    def _leer_manifiesto(self) -> dict[str, str]:
        if not self._manifiesto_path.is_file():
            return {}
        try:
            return dict(json.loads(self._manifiesto_path.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            # Corrupto: empezar de cero solo provoca re-descargas, nunca borrados de archivos ajenos.
            logger.warning("Manifiesto de sync ilegible (%s); se reconstruye", self._manifiesto_path)
            return {}

    def _guardar_manifiesto(self, manifiesto: dict[str, str]) -> None:
        self._manifiesto_path.parent.mkdir(parents=True, exist_ok=True)
        _escribir_atomico(self._manifiesto_path, json.dumps(manifiesto, indent=2, sort_keys=True, ensure_ascii=False))

    def _guardar_historial(self, resumen: ResumenSync) -> None:
        try:
            self._historial_path.parent.mkdir(parents=True, exist_ok=True)
            with self._historial_path.open("a", encoding="utf-8") as f:
                f.write(resumen.model_dump_json() + "\n")
        except OSError:
            logger.exception("No se pudo escribir el historial de sync")
