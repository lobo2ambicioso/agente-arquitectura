"""Few-shot dinámico: banco YAML -> colección Qdrant aparte -> ejemplos más parecidos a la pregunta.

La similitud se calcula solo sobre la PREGUNTA de cada ejemplo, con los mismos embeddings
(bge-m3) que el corpus. Se busca primero dentro del tipo clasificado y, si no hay bastantes,
se completa con los más parecidos de los demás tipos.
"""

import logging
import uuid
from collections import Counter
from pathlib import Path

import yaml
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.modules.agent.schemas import TipoPregunta
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.fewshot.schemas import ArchivoBanco, EjemploFewShot, IndexFewShotResponse, SeleccionFewShot

logger = logging.getLogger(__name__)

NAMESPACE_FEWSHOT = uuid.UUID("6f1c2d3e-4b5a-4c6d-8e7f-90a1b2c3d4e5")


class BancoInvalido(ValueError):
    """Un YAML del banco no cumple el esquema (mensaje con fichero y error)."""


class FewShotNoIndexado(RuntimeError):
    """La colección few-shot no existe todavía."""


def cargar_banco(directorio: Path) -> dict[str, EjemploFewShot]:
    """Lee y valida bank/*.yaml. Devuelve {id: ejemplo}. Lanza BancoInvalido si algo no cuadra."""
    ejemplos: dict[str, EjemploFewShot] = {}
    ficheros = sorted(Path(directorio).glob("*.yaml"))
    if not ficheros:
        raise BancoInvalido(f"No hay ficheros .yaml en {directorio}")
    for fichero in ficheros:
        try:
            archivo = ArchivoBanco.model_validate(yaml.safe_load(fichero.read_text(encoding="utf-8")))
        except (yaml.YAMLError, ValidationError) as exc:
            raise BancoInvalido(f"{fichero.name}: {exc}") from exc
        if archivo.tipo.value != fichero.stem:
            raise BancoInvalido(f"{fichero.name}: el tipo '{archivo.tipo.value}' no coincide con el nombre del fichero")
        for e in archivo.ejemplos:
            if e.id in ejemplos:
                raise BancoInvalido(f"{fichero.name}: id duplicado '{e.id}'")
            ejemplos[e.id] = e
    return ejemplos


class FewShotSelector:
    """Indexa el banco en QDRANT_FEWSHOT_COLLECTION y selecciona ejemplos por similitud."""

    def __init__(self, settings: Settings, embeddings: EmbeddingsClient, qdrant: QdrantClient) -> None:
        self._dir = settings.fewshot_bank_dir
        self._coleccion = settings.qdrant_fewshot_collection
        self._n = settings.fewshot_n
        self._embeddings = embeddings
        self._qdrant = qdrant
        self._banco: dict[str, EjemploFewShot] | None = None

    @property
    def banco(self) -> dict[str, EjemploFewShot]:
        """Banco cargado de forma perezosa (y validado) la primera vez que se usa."""
        if self._banco is None:
            self._banco = cargar_banco(self._dir)
        return self._banco

    def indexar(self) -> IndexFewShotResponse:
        """Recarga el banco y recrea la colección: el YAML es la única fuente de verdad."""
        self._banco = cargar_banco(self._dir)
        ejemplos = list(self._banco.values())
        vectores = self._embeddings.embed([e.pregunta for e in ejemplos])

        if self._qdrant.collection_exists(self._coleccion):
            self._qdrant.delete_collection(self._coleccion)
        self._qdrant.create_collection(
            self._coleccion,
            vectors_config=models.VectorParams(size=self._embeddings.dimension, distance=models.Distance.COSINE),
        )
        self._qdrant.upsert(
            self._coleccion,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(NAMESPACE_FEWSHOT, e.id)), vector=v, payload={"id": e.id, "tipo": e.tipo.value}
                )
                for e, v in zip(ejemplos, vectores, strict=True)
            ],
            wait=True,
        )
        por_tipo = Counter(e.tipo.value for e in ejemplos)
        logger.info("Few-shot indexado: %d ejemplos en '%s' %s", len(ejemplos), self._coleccion, dict(por_tipo))
        return IndexFewShotResponse(coleccion=self._coleccion, ejemplos=len(ejemplos), por_tipo=dict(por_tipo))

    def seleccionar(self, pregunta: str, tipo: TipoPregunta, n: int | None = None) -> SeleccionFewShot:
        """Los n ejemplos más parecidos del mismo tipo; si faltan, se completa con los de otros tipos."""
        n = self._n if n is None else n
        if n <= 0:
            return SeleccionFewShot()
        if not self._qdrant.collection_exists(self._coleccion):
            raise FewShotNoIndexado(f"La colección '{self._coleccion}' no existe; ejecuta POST /fewshot/index.")

        vector = self._embeddings.embed([pregunta])[0]
        del_tipo = self._buscar(vector, n, models.Filter(must=[_es_tipo(tipo)]))
        relleno = []
        if len(del_tipo) < n:
            relleno = self._buscar(vector, n - len(del_tipo), models.Filter(must_not=[_es_tipo(tipo)]))
        return SeleccionFewShot(ejemplos=del_tipo + relleno)

    def _buscar(self, vector: list[float], limite: int, filtro: models.Filter) -> list[EjemploFewShot]:
        puntos = self._qdrant.query_points(self._coleccion, query=vector, limit=limite, query_filter=filtro).points
        ejemplos = []
        for p in puntos:
            id_ = (p.payload or {}).get("id")
            ejemplo = self.banco.get(id_)
            if ejemplo is None:  # se reindexó desde otro proceso con el YAML nuevo: recargar una vez
                self._banco = None
                ejemplo = self.banco.get(id_)
            if ejemplo is None:  # el YAML cambió y no se reindexó
                logger.warning("Ejemplo few-shot indexado que ya no está en el banco: %s", p.payload)
                continue
            ejemplos.append(ejemplo)
        return ejemplos


def _es_tipo(tipo: TipoPregunta) -> models.FieldCondition:
    return models.FieldCondition(key="tipo", match=models.MatchValue(value=tipo.value))
