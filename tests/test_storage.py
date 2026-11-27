"""Clientes de almacenamiento: el mismo contrato para R2 (con moto) y para el mock en carpeta local."""

import hashlib
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from app.core.config import Settings
from app.modules.storage.client import (
    MockStorageClient,
    R2StorageClient,
    StorageClient,
    StorageError,
    StorageNoConfigurado,
    create_storage_client,
)

BUCKET = "corpus-test"


@pytest.fixture
def r2():
    """R2StorageClient sobre un S3 simulado por moto (mismo API que R2)."""
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="k", aws_secret_access_key="s")
        s3.create_bucket(Bucket=BUCKET)
        yield R2StorageClient("https://ignorado", "k", "s", BUCKET, prefix="corpus/", client=s3), s3


@pytest.fixture
def mock(tmp_path: Path) -> MockStorageClient:
    return MockStorageClient(tmp_path / "mock_r2", prefix="corpus/")


@pytest.fixture(params=["r2", "mock"])
def cliente(request, r2, mock) -> StorageClient:
    return r2[0] if request.param == "r2" else mock


# ---------------------------------------------------------------- contrato común


def test_contrato_subir_listar_descargar_borrar(cliente: StorageClient, tmp_path: Path) -> None:
    assert cliente.listar() == []
    cliente.subir("a.pdf", b"%PDF uno")
    cliente.subir("b.md", b"# dos")

    objetos = {o.nombre: o for o in cliente.listar()}
    assert set(objetos) == {"a.pdf", "b.md"}  # sin el prefijo "corpus/"
    assert objetos["a.pdf"].tamano == 8
    assert objetos["a.pdf"].etag == hashlib.md5(b"%PDF uno").hexdigest()  # sin comillas
    assert objetos["a.pdf"].modificado.tzinfo is not None

    destino = tmp_path / "bajado.pdf"
    cliente.descargar("a.pdf", destino)
    assert destino.read_bytes() == b"%PDF uno"

    cliente.borrar("a.pdf")
    assert [o.nombre for o in cliente.listar()] == ["b.md"]


def test_contrato_etag_cambia_con_el_contenido(cliente: StorageClient) -> None:
    cliente.subir("a.pdf", b"v1")
    antes = cliente.listar()[0].etag
    cliente.subir("a.pdf", b"v2")
    assert cliente.listar()[0].etag != antes


def test_contrato_descargar_inexistente(cliente: StorageClient, tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="no-existe.pdf"):
        cliente.descargar("no-existe.pdf", tmp_path / "x")


# ---------------------------------------------------------------- específicos de R2


def test_r2_ignora_fuera_del_prefijo_y_carpetas(r2) -> None:
    cliente, s3 = r2
    s3.put_object(Bucket=BUCKET, Key="otra/x.pdf", Body=b"x")
    s3.put_object(Bucket=BUCKET, Key="corpus/", Body=b"")
    s3.put_object(Bucket=BUCKET, Key="corpus/sub/", Body=b"")
    s3.put_object(Bucket=BUCKET, Key="corpus/sub/y.pdf", Body=b"y")
    assert [o.nombre for o in cliente.listar()] == ["sub/y.pdf"]


def test_r2_pagina_mas_de_1000_objetos(r2) -> None:
    cliente, s3 = r2
    for i in range(1005):
        s3.put_object(Bucket=BUCKET, Key=f"corpus/d{i:04}.md", Body=b"x")
    assert len(cliente.listar()) == 1005


def test_r2_bucket_inexistente_es_storage_error() -> None:
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="k", aws_secret_access_key="s")
        with pytest.raises(StorageError, match="No se pudo listar"):
            R2StorageClient("https://x", "k", "s", "no-existe", client=s3).listar()


# ---------------------------------------------------------------- mock


def test_mock_guarda_en_carpeta_del_prefijo(mock: MockStorageClient, tmp_path: Path) -> None:
    mock.subir("a.pdf", b"x")
    assert (tmp_path / "mock_r2" / "corpus" / "a.pdf").read_bytes() == b"x"


def test_mock_rechaza_rutas_fuera_del_bucket(mock: MockStorageClient) -> None:
    with pytest.raises(StorageError, match="no válido"):
        mock.subir("../../fuera.pdf", b"x")


# ---------------------------------------------------------------- fábrica y config


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, llm_model_classifier="c", llm_model_answer="a", **kw)


def test_fabrica_mock_por_defecto(tmp_path: Path) -> None:
    s = _settings(mock_r2_dir=tmp_path)
    assert s.storage_backend == "mock"
    assert isinstance(create_storage_client(s), MockStorageClient)


def test_fabrica_r2_endpoint_region_y_firma() -> None:
    s = _settings(
        storage_backend="r2", r2_account_id="abc123", r2_access_key_id="AK", r2_secret_access_key="SK", r2_bucket="b"
    )
    cliente = create_storage_client(s)
    assert isinstance(cliente, R2StorageClient)
    meta = cliente._s3.meta
    assert meta.endpoint_url == "https://abc123.r2.cloudflarestorage.com"
    assert meta.region_name == "auto"
    assert meta.config.signature_version == "s3v4"
    assert cliente._prefix == "corpus/"


def test_fabrica_r2_sin_credenciales_dice_cuales_faltan() -> None:
    s = _settings(storage_backend="r2", r2_account_id="abc", r2_bucket="b")
    with pytest.raises(StorageNoConfigurado, match="R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY"):
        create_storage_client(s)


def test_config_sync_por_defecto(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SYNC_ENABLED", "ADMIN_API_KEY", "STORAGE_BACKEND"):
        monkeypatch.delenv(var, raising=False)  # conftest los fija para el resto de tests
    s = _settings()
    assert (s.sync_enabled, s.sync_interval_hours, s.sync_on_startup, s.r2_prefix) == (True, 5, True, "corpus/")
    assert s.r2_secret_access_key is None and s.admin_api_key is None
    assert "SK" not in repr(_settings(r2_secret_access_key="SK"))  # SecretStr no se filtra en logs
