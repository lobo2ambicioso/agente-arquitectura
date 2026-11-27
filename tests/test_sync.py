"""SyncService (con MockStorageClient), scheduler y endpoints /sync/* + protección de /rag/ingest."""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest
from apscheduler.triggers.interval import IntervalTrigger
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.deps import get_ingestor, get_sync_service
from app.main import app
from app.modules.rag.ingest import Ingestor, ResultadoArchivo
from app.modules.storage import sync as sync_mod
from app.modules.storage.client import MockStorageClient, StorageError
from app.modules.storage.scheduler import JOB_ID, JOB_STARTUP_ID, crear_scheduler, proxima_ejecucion
from app.modules.storage.schemas import ResumenSync
from app.modules.storage.sync import SyncService
from tests.test_rag import DIM, FakeEmbeddings

CABECERA = {"X-API-Key": "clave-admin-test"}


def _settings(tmp_path: Path, **kw) -> Settings:
    base = dict(
        _env_file=None,
        llm_model_classifier="c",
        llm_model_answer="a",
        corpus_dir=tmp_path / "corpus",
        adr_dir=tmp_path / "adr",
        mock_r2_dir=tmp_path / "mock_r2",
        sync_manifest_path=tmp_path / "data" / "sync_manifest.json",
        sync_history_path=tmp_path / "data" / "sync_history.jsonl",
        embeddings_dim=DIM,
        chunk_size=200,
        chunk_overlap=20,
        qdrant_collection="test_sync",
    )
    return Settings(**{**base, **kw})


class IngestorEspia:
    """Registra qué reindexa y qué borra la sync; puede fallar para un documento concreto."""

    def __init__(self, falla_en: str | None = None) -> None:
        self.ingestados: list[str] = []
        self.eliminados: list[str] = []
        self.falla_en = falla_en

    def asegurar_coleccion(self, reset: bool = False) -> None:
        pass

    def ingestar_archivo(self, ruta: Path, tipo=None) -> ResultadoArchivo:
        if ruta.name == self.falla_en:
            raise RuntimeError("Ollama caído")
        self.ingestados.append(ruta.name)
        return ResultadoArchivo(documento=ruta.name, chunks=1)

    def eliminar_documento(self, documento: str) -> None:
        self.eliminados.append(documento)


class BucketFalla(MockStorageClient):
    """Mock cuya descarga falla para un nombre concreto."""

    def __init__(self, *a, falla_en: str, **kw) -> None:
        super().__init__(*a, **kw)
        self.falla_en = falla_en

    def descargar(self, nombre: str, destino: Path) -> None:
        if nombre == self.falla_en:
            destino.write_bytes(b"a medias")  # simula una descarga cortada
            raise StorageError(f"timeout descargando {nombre}")
        super().descargar(nombre, destino)


@pytest.fixture
def entorno(tmp_path: Path):
    settings = _settings(tmp_path)
    bucket = MockStorageClient(settings.mock_r2_dir, settings.r2_prefix)
    ingestor = IngestorEspia()
    return settings, bucket, ingestor, SyncService(settings, bucket, ingestor)


# ---------------------------------------------------------------- casos de sincronización


def test_nuevo_se_descarga_e_indexa(entorno) -> None:
    settings, bucket, ingestor, sync = entorno
    bucket.subir("nuevo.pdf", b"%PDF-1")
    r = sync.sincronizar("manual")

    assert (r.estado, r.nuevos, r.actualizados, r.eliminados, r.sin_cambios) == ("ok", 1, 0, 0, 0)
    assert r.archivos == {"nuevos": ["nuevo.pdf"]} and r.disparado_por == "manual"
    assert (settings.corpus_dir / "nuevo.pdf").read_bytes() == b"%PDF-1"
    assert ingestor.ingestados == ["nuevo.pdf"]
    manifiesto = json.loads(settings.sync_manifest_path.read_text())
    assert manifiesto == {"nuevo.pdf": bucket.listar()[0].etag}
    assert r.fin >= r.inicio and r.duracion_s >= 0


def test_sin_cambios_no_descarga_ni_reindexa(entorno) -> None:
    _, bucket, ingestor, sync = entorno
    bucket.subir("a.md", b"# A")
    sync.sincronizar()
    r = sync.sincronizar("cron")
    assert (r.nuevos, r.actualizados, r.sin_cambios) == (0, 0, 1)
    assert ingestor.ingestados == ["a.md"]  # solo la primera vez


def test_actualizado_por_etag_distinto(entorno) -> None:
    settings, bucket, ingestor, sync = entorno
    bucket.subir("a.md", b"# v1")
    sync.sincronizar()
    bucket.subir("a.md", b"# v2")
    r = sync.sincronizar()
    assert (r.nuevos, r.actualizados) == (0, 1) and r.archivos == {"actualizados": ["a.md"]}
    assert (settings.corpus_dir / "a.md").read_bytes() == b"# v2"
    assert ingestor.ingestados == ["a.md", "a.md"]


def test_eliminado_en_bucket_borra_local_y_chunks(entorno) -> None:
    settings, bucket, ingestor, sync = entorno
    bucket.subir("a.pdf", b"x")
    bucket.subir("b.pdf", b"y")
    sync.sincronizar()
    bucket.borrar("a.pdf")
    r = sync.sincronizar()
    assert (r.eliminados, r.sin_cambios) == (1, 1) and r.archivos == {"eliminados": ["a.pdf"]}
    assert not (settings.corpus_dir / "a.pdf").exists()
    assert ingestor.eliminados == ["a.pdf"]
    assert json.loads(settings.sync_manifest_path.read_text()).keys() == {"b.pdf"}


def test_no_toca_archivos_locales_que_no_trajo_la_sync(entorno) -> None:
    """El corpus/ ya existente (puesto a mano) sobrevive aunque el bucket esté vacío."""
    settings, _, ingestor, sync = entorno
    settings.corpus_dir.mkdir(parents=True)
    (settings.corpus_dir / "articulo_1.pdf").write_bytes(b"real")
    r = sync.sincronizar()
    assert (r.eliminados, r.nuevos) == (0, 0)
    assert (settings.corpus_dir / "articulo_1.pdf").read_bytes() == b"real"
    assert ingestor.eliminados == []


def test_archivo_local_borrado_se_vuelve_a_descargar(entorno) -> None:
    settings, bucket, _, sync = entorno
    bucket.subir("a.md", b"# A")
    sync.sincronizar()
    (settings.corpus_dir / "a.md").unlink()
    r = sync.sincronizar()
    assert r.actualizados == 1 and (settings.corpus_dir / "a.md").exists()


def test_extensiones_y_subcarpetas_ignoradas(entorno) -> None:
    settings, bucket, ingestor, sync = entorno
    for nombre in ("doc.PDF", "nota.md", "foto.png", "datos.csv", "sub/x.pdf"):
        bucket.subir(nombre, b"x")
    r = sync.sincronizar()
    assert r.nuevos == 2 and r.ignorados == 3
    assert sorted(r.archivos["ignorados"]) == ["datos.csv", "foto.png", "sub/x.pdf"]
    assert sorted(ingestor.ingestados) == ["doc.PDF", "nota.md"]
    assert not (settings.corpus_dir / "foto.png").exists()


def test_error_de_descarga_no_detiene_el_resto(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    bucket = BucketFalla(settings.mock_r2_dir, settings.r2_prefix, falla_en="b.pdf")
    for n in ("a.pdf", "b.pdf", "c.pdf"):
        bucket.subir(n, n.encode())
    ingestor = IngestorEspia()
    r = SyncService(settings, bucket, ingestor).sincronizar()

    assert r.estado == "con_errores" and r.nuevos == 2
    assert len(r.errores) == 1 and r.errores[0].startswith("b.pdf: StorageError: timeout")
    assert ingestor.ingestados == ["a.pdf", "c.pdf"]
    assert not (settings.corpus_dir / "b.pdf").exists()  # ni el archivo final
    assert not list(settings.corpus_dir.glob("*.tmp"))  # ni el temporal a medias
    assert "b.pdf" not in json.loads(settings.sync_manifest_path.read_text())  # se reintentará

    bucket.falla_en = None
    r2 = SyncService(settings, bucket, ingestor).sincronizar()
    assert (r2.estado, r2.nuevos, r2.sin_cambios) == ("ok", 1, 2)


def test_error_de_indexado_se_reintenta_en_la_siguiente(entorno) -> None:
    settings, bucket, _, _ = entorno
    bucket.subir("a.md", b"# A")
    roto = SyncService(settings, bucket, IngestorEspia(falla_en="a.md"))
    assert roto.sincronizar().errores[0] == "a.md: RuntimeError: Ollama caído"
    bien = IngestorEspia()
    assert SyncService(settings, bucket, bien).sincronizar().nuevos == 1 and bien.ingestados == ["a.md"]


def test_bucket_inaccesible_aborta_con_estado_error(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    class SinRed(MockStorageClient):
        def listar(self):
            raise StorageError("credenciales inválidas")

    r = SyncService(settings, SinRed(settings.mock_r2_dir), IngestorEspia()).sincronizar()
    assert r.estado == "error" and "credenciales inválidas" in r.errores[0]


def test_manifiesto_corrupto_no_borra_nada(entorno) -> None:
    settings, bucket, ingestor, sync = entorno
    settings.sync_manifest_path.parent.mkdir(parents=True)
    settings.sync_manifest_path.write_text("{roto")
    bucket.subir("a.md", b"# A")
    r = sync.sincronizar()
    assert r.nuevos == 1 and ingestor.eliminados == []


def test_lock_impide_ejecucion_concurrente(entorno) -> None:
    _, bucket, ingestor, sync = entorno
    bucket.subir("a.md", b"# A")
    assert sync_mod._LOCK.acquire(blocking=False)  # otra sync "en curso"
    try:
        assert sync_mod.sync_en_curso() is True
        r = sync.sincronizar("cron")
        assert r.estado == "en_curso" and r.nuevos == 0
        assert ingestor.ingestados == []
    finally:
        sync_mod._LOCK.release()
    assert sync.sincronizar().nuevos == 1
    assert sync.historial()[0].estado == "ok" and len(sync.historial()) == 1  # "en_curso" no se registra


def test_lock_con_hilos_reales(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    bucket = MockStorageClient(settings.mock_r2_dir, settings.r2_prefix)
    bucket.subir("a.md", b"# A")
    dentro, soltar = threading.Event(), threading.Event()

    class Lento(IngestorEspia):
        def ingestar_archivo(self, ruta, tipo=None):
            dentro.set()
            soltar.wait(5)
            return super().ingestar_archivo(ruta, tipo)

    sync = SyncService(settings, bucket, Lento())
    hilo = threading.Thread(target=sync.sincronizar, args=("cron",))
    hilo.start()
    assert dentro.wait(5)
    assert sync.sincronizar("manual").estado == "en_curso"
    soltar.set()
    hilo.join(5)
    assert sync.ultima().disparado_por == "cron"


def test_historial_jsonl_mas_reciente_primero(entorno) -> None:
    settings, bucket, _, sync = entorno
    sync.sincronizar("startup")
    bucket.subir("a.md", b"# A")
    sync.sincronizar("cron")
    sync.sincronizar("manual")
    assert [h.disparado_por for h in sync.historial()] == ["manual", "cron", "startup"]
    assert [h.disparado_por for h in sync.historial(1)] == ["manual"]
    assert len(settings.sync_history_path.read_text().splitlines()) == 3


# ---------------------------------------------------------------- integración con Qdrant real (en memoria)


def _puntos(qdrant: QdrantClient, coleccion: str, documento: str) -> int:
    filtro = models.Filter(must=[models.FieldCondition(key="documento", match=models.MatchValue(value=documento))])
    return qdrant.count(coleccion, count_filter=filtro, exact=True).count


def test_integracion_reindexa_solo_lo_que_cambia_y_borra_chunks(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    qdrant = QdrantClient(":memory:")
    ingestor = Ingestor(settings, FakeEmbeddings(), qdrant)
    bucket = MockStorageClient(settings.mock_r2_dir, settings.r2_prefix)
    sync = SyncService(settings, bucket, ingestor)

    bucket.subir("demo.md", "# Demo\n\nLa sincronización trae este documento desde R2.\n".encode())
    bucket.subir("otro.md", "# Otro\n\nOtro documento distinto.\n".encode())
    assert sync.sincronizar().nuevos == 2
    assert _puntos(qdrant, "test_sync", "demo.md") > 0

    bucket.subir("demo.md", ("# Demo\n\n" + "Contenido nuevo y mucho más largo. " * 30 + "\n").encode())
    assert sync.sincronizar().actualizados == 1
    assert _puntos(qdrant, "test_sync", "demo.md") > 1  # reindexado con el contenido nuevo

    bucket.borrar("demo.md")
    r = sync.sincronizar()
    assert r.eliminados == 1
    assert _puntos(qdrant, "test_sync", "demo.md") == 0
    assert _puntos(qdrant, "test_sync", "otro.md") > 0  # el resto no se toca


# ---------------------------------------------------------------- scheduler


def _ejecutar(disparado_por: str) -> None:
    pass


def test_scheduler_registra_job_cada_5h(tmp_path: Path) -> None:
    scheduler = crear_scheduler(_settings(tmp_path, sync_enabled=True, sync_on_startup=False), _ejecutar)
    job = scheduler.get_job(JOB_ID)
    assert isinstance(job.trigger, IntervalTrigger)
    assert job.trigger.interval.total_seconds() == 5 * 3600
    assert (job.max_instances, job.coalesce) == (1, True)
    assert job.kwargs == {"disparado_por": "cron"}
    assert scheduler.get_job(JOB_STARTUP_ID) is None


def test_scheduler_sync_on_startup(tmp_path: Path) -> None:
    scheduler = crear_scheduler(_settings(tmp_path, sync_enabled=True, sync_on_startup=True), _ejecutar)
    assert scheduler.get_job(JOB_STARTUP_ID).kwargs == {"disparado_por": "startup"}


def test_scheduler_no_se_crea_si_sync_desactivada(tmp_path: Path) -> None:
    assert crear_scheduler(_settings(tmp_path, sync_enabled=False), _ejecutar) is None
    assert proxima_ejecucion(None) is None


def test_scheduler_proxima_ejecucion_en_5h(tmp_path: Path) -> None:
    scheduler = crear_scheduler(_settings(tmp_path, sync_enabled=True, sync_on_startup=False), _ejecutar)
    scheduler.start(paused=True)
    try:
        delta = proxima_ejecucion(scheduler) - datetime.now(timezone.utc)
        assert 4.99 * 3600 < delta.total_seconds() <= 5 * 3600
    finally:
        scheduler.shutdown(wait=False)


# ---------------------------------------------------------------- endpoints


@pytest.fixture
def api(entorno):
    settings, bucket, ingestor, sync = entorno
    app.dependency_overrides[get_sync_service] = lambda: sync
    yield TestClient(app), bucket, ingestor
    app.dependency_overrides.clear()
    app.state.scheduler = None


@pytest.mark.parametrize(
    ("metodo", "ruta"),
    [("post", "/sync/run"), ("get", "/sync/status"), ("get", "/sync/history"), ("get", "/sync/remote"), ("post", "/rag/ingest")],
)
@pytest.mark.parametrize("cabeceras", [{}, {"X-API-Key": "incorrecta"}])
def test_sin_api_key_valida_401(api, metodo: str, ruta: str, cabeceras: dict) -> None:
    cliente, *_ = api
    resp = getattr(cliente, metodo)(ruta, headers=cabeceras)
    assert resp.status_code == 401


def test_sin_admin_api_key_configurada_503(api, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import get_settings

    cliente, *_ = api
    sin_clave = get_settings().model_copy(update={"admin_api_key": None})
    app.dependency_overrides[get_settings] = lambda: sin_clave
    assert cliente.get("/sync/status", headers=CABECERA).status_code == 503


def test_run_devuelve_resumen(api) -> None:
    cliente, bucket, _ = api
    bucket.subir("nuevo.pdf", b"%PDF")
    body = cliente.post("/sync/run", headers=CABECERA).json()
    assert body["estado"] == "ok" and body["nuevos"] == 1 and body["disparado_por"] == "manual"
    assert set(body) >= {"inicio", "fin", "duracion_s", "nuevos", "actualizados", "eliminados", "sin_cambios", "errores"}


def test_run_background_202(api) -> None:
    cliente, bucket, ingestor = api
    bucket.subir("a.md", b"# A")
    resp = cliente.post("/sync/run", params={"background": "true"}, headers=CABECERA)
    assert resp.status_code == 202 and resp.json()["estado"] == "programada"
    assert ingestor.ingestados == ["a.md"]  # TestClient ejecuta la tarea al cerrar la respuesta


def test_run_background_con_sync_en_curso(api) -> None:
    cliente, *_ = api
    with sync_mod._LOCK:
        resp = cliente.post("/sync/run", params={"background": "true"}, headers=CABECERA)
    assert resp.status_code == 202 and resp.json()["estado"] == "en_curso"


def test_status_muestra_proxima_ejecucion_y_ultima(api, tmp_path: Path) -> None:
    cliente, *_ = api
    cliente.post("/sync/run", headers=CABECERA)
    scheduler = crear_scheduler(_settings(tmp_path, sync_enabled=True, sync_on_startup=False), _ejecutar)
    scheduler.start(paused=True)
    app.state.scheduler = scheduler
    try:
        body = cliente.get("/sync/status", headers=CABECERA).json()
    finally:
        scheduler.shutdown(wait=False)
    assert body["proxima_ejecucion"] is not None
    assert body["en_curso"] is False and body["backend"] == "mock"
    assert body["ultima"]["disparado_por"] == "manual"


def test_history_y_remote(api) -> None:
    cliente, bucket, _ = api
    bucket.subir("a.md", b"# A")
    cliente.post("/sync/run", headers=CABECERA)
    cliente.post("/sync/run", headers=CABECERA)
    historial = cliente.get("/sync/history", params={"limit": 1}, headers=CABECERA).json()
    assert len(historial) == 1 and historial[0]["sin_cambios"] == 1
    remoto = cliente.get("/sync/remote", headers=CABECERA).json()
    assert [o["nombre"] for o in remoto] == ["a.md"] and set(remoto[0]) == {"nombre", "tamano", "etag", "modificado"}


def test_rag_ingest_con_api_key(api) -> None:
    from unittest.mock import MagicMock

    cliente, *_ = api
    ingestor = MagicMock()
    ingestor.ingestar.return_value = {
        "documentos": 0, "paginas": 0, "secciones": 0, "chunks": 0, "omitidos": 0, "duracion_s": 0.0,
    }
    app.dependency_overrides[get_ingestor] = lambda: ingestor
    assert cliente.post("/rag/ingest", headers=CABECERA).status_code == 200
    ingestor.ingestar.assert_called_once()


def test_resumen_serializable() -> None:
    r = ResumenSync(estado="ok", disparado_por="cron", inicio=datetime.now(timezone.utc))
    assert ResumenSync.model_validate_json(r.model_dump_json()) == r
