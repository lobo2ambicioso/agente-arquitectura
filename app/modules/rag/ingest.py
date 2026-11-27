"""Ingesta del corpus: carga, fragmentación, embeddings e indexación en Qdrant."""

from pathlib import Path

from app.core.config import Settings
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.rag.schemas import IngestResponse


class Ingestor:
    """Carga documentos, los fragmenta y los indexa en Qdrant."""

    def __init__(self, settings: Settings, embeddings: EmbeddingsClient) -> None:
        """Guardará settings y el cliente de embeddings; preparará QdrantClient y text splitter."""
        pass

    def ingestar(self, ruta: Path | None = None, recrear_coleccion: bool = False) -> IngestResponse:
        """Recorrerá la ruta (o CORPUS_DIR), procesará cada documento y devolverá el resumen."""
        raise NotImplementedError

    def cargar_documento(self, ruta: Path) -> list[tuple[str, str]]:
        """Leerá un PDF/MD/TXT y devolverá pares (seccion_pagina, texto)."""
        raise NotImplementedError

    def fragmentar(self, documento: str, paginas: list[tuple[str, str]]) -> list[dict]:
        """Dividirá el texto en chunks con solapamiento conservando metadatos (ver ADR-002)."""
        raise NotImplementedError

    def indexar(self, fragmentos: list[dict]) -> int:
        """Calculará embeddings por lotes con EmbeddingsClient, hará upsert en Qdrant y devolverá el total."""
        raise NotImplementedError

    def asegurar_coleccion(self, recrear: bool = False) -> None:
        """Creará (o recreará) QDRANT_COLLECTION con size=EMBEDDINGS_DIM y Distance.COSINE.

        Verificará que embeddings.dimension coincide con EMBEDDINGS_DIM antes de crearla.
        """
        raise NotImplementedError
