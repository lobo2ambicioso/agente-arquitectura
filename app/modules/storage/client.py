"""Clientes de almacenamiento con el mismo contrato: Cloudflare R2 (boto3) y un mock en carpeta local.

El servidor solo usa listar() y descargar(). subir() y borrar() existen para el mock, los tests
y scripts/mock_r2.py (en producción los archivos se suben a R2 a mano).
"""

import hashlib
import shutil
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.core.config import Settings
from app.modules.storage.schemas import ObjetoRemoto


class StorageError(RuntimeError):
    """Fallo al hablar con el almacenamiento (credenciales, red, objeto inexistente...)."""


class StorageNoConfigurado(ValueError):
    """Faltan variables de entorno para el backend elegido."""


class StorageClient(ABC):
    """Bucket con los archivos del corpus bajo un prefijo."""

    backend: str = ""

    @abstractmethod
    def listar(self) -> list[ObjetoRemoto]:
        """Objetos bajo el prefijo (sin "carpetas"), con nombre relativo al prefijo."""

    @abstractmethod
    def descargar(self, nombre: str, destino: Path) -> None:
        """Escribe el objeto `nombre` en `destino`."""

    @abstractmethod
    def subir(self, nombre: str, datos: bytes) -> None:
        """Sube `datos` como `nombre` (mock, tests y scripts)."""

    @abstractmethod
    def borrar(self, nombre: str) -> None:
        """Borra `nombre` (mock, tests y scripts)."""


def _prefijo(prefix: str) -> str:
    """'corpus' -> 'corpus/'; '' se queda vacío (raíz del bucket)."""
    prefix = prefix.strip("/")
    return f"{prefix}/" if prefix else ""


class R2StorageClient(StorageClient):
    """Cloudflare R2 vía API S3 (boto3, firma v4, región "auto")."""

    backend = "r2"

    def __init__(
        self,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
        prefix: str = "corpus/",
        client=None,
    ) -> None:
        """`client` permite inyectar un cliente boto3 ya construido (tests con moto)."""
        self._bucket = bucket
        self._prefix = _prefijo(prefix)
        self._s3 = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",
            config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
        )

    def _clave(self, nombre: str) -> str:
        return self._prefix + nombre

    def listar(self) -> list[ObjetoRemoto]:
        objetos = []
        try:
            for pagina in self._s3.get_paginator("list_objects_v2").paginate(Bucket=self._bucket, Prefix=self._prefix):
                for o in pagina.get("Contents", []):
                    nombre = o["Key"][len(self._prefix):]
                    if not nombre or nombre.endswith("/"):
                        continue  # el propio prefijo o una "carpeta" vacía
                    objetos.append(
                        ObjetoRemoto(
                            nombre=nombre, tamano=o["Size"], etag=o["ETag"].strip('"'), modificado=o["LastModified"]
                        )
                    )
        except (BotoCoreError, ClientError) as exc:
            raise StorageError(f"No se pudo listar r2://{self._bucket}/{self._prefix}: {exc}") from exc
        return objetos

    def descargar(self, nombre: str, destino: Path) -> None:
        try:
            self._s3.download_file(self._bucket, self._clave(nombre), str(destino))
        except (BotoCoreError, ClientError) as exc:
            raise StorageError(f"No se pudo descargar '{nombre}': {exc}") from exc

    def subir(self, nombre: str, datos: bytes) -> None:
        try:
            self._s3.put_object(Bucket=self._bucket, Key=self._clave(nombre), Body=datos)
        except (BotoCoreError, ClientError) as exc:
            raise StorageError(f"No se pudo subir '{nombre}': {exc}") from exc

    def borrar(self, nombre: str) -> None:
        try:
            self._s3.delete_object(Bucket=self._bucket, Key=self._clave(nombre))
        except (BotoCoreError, ClientError) as exc:
            raise StorageError(f"No se pudo borrar '{nombre}': {exc}") from exc


class MockStorageClient(StorageClient):
    """Bucket simulado en <raiz>/<prefijo>/ con el mismo contrato (etag = md5, como R2 sin multipart)."""

    backend = "mock"

    def __init__(self, raiz: Path, prefix: str = "corpus/") -> None:
        self._dir = Path(raiz) / _prefijo(prefix)

    def _ruta(self, nombre: str) -> Path:
        ruta = (self._dir / nombre).resolve()
        if self._dir.resolve() not in ruta.parents:
            raise StorageError(f"Nombre no válido: '{nombre}'")
        return ruta

    def listar(self) -> list[ObjetoRemoto]:
        if not self._dir.is_dir():
            return []
        return [
            ObjetoRemoto(
                nombre=r.relative_to(self._dir).as_posix(),
                tamano=r.stat().st_size,
                etag=hashlib.md5(r.read_bytes()).hexdigest(),
                modificado=datetime.fromtimestamp(r.stat().st_mtime, tz=timezone.utc),
            )
            for r in sorted(self._dir.rglob("*"))
            if r.is_file()
        ]

    def descargar(self, nombre: str, destino: Path) -> None:
        origen = self._ruta(nombre)
        if not origen.is_file():
            raise StorageError(f"No existe '{nombre}' en el bucket mock")
        shutil.copyfile(origen, destino)

    def subir(self, nombre: str, datos: bytes) -> None:
        ruta = self._ruta(nombre)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(datos)

    def borrar(self, nombre: str) -> None:
        ruta = self._ruta(nombre)
        if not ruta.is_file():
            raise StorageError(f"No existe '{nombre}' en el bucket mock")
        ruta.unlink()


def create_storage_client(settings: Settings) -> StorageClient:
    """Cliente según STORAGE_BACKEND. Con r2 exige las credenciales (StorageNoConfigurado si faltan)."""
    if settings.storage_backend == "mock":
        return MockStorageClient(settings.mock_r2_dir, settings.r2_prefix)

    secreto = settings.r2_secret_access_key.get_secret_value() if settings.r2_secret_access_key else ""
    faltan = [
        var
        for var, valor in (
            ("R2_ACCOUNT_ID", settings.r2_account_id),
            ("R2_ACCESS_KEY_ID", settings.r2_access_key_id),
            ("R2_SECRET_ACCESS_KEY", secreto),
            ("R2_BUCKET", settings.r2_bucket),
        )
        if not valor.strip()
    ]
    if faltan:
        raise StorageNoConfigurado(f"STORAGE_BACKEND=r2 necesita {', '.join(faltan)} en .env.")
    return R2StorageClient(
        endpoint_url=settings.r2_endpoint_url,
        access_key_id=settings.r2_access_key_id,
        secret_access_key=secreto,
        bucket=settings.r2_bucket,
        prefix=settings.r2_prefix,
    )
