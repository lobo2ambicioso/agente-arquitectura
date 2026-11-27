"""Recuperación top-k de fragmentos desde Qdrant."""

from qdrant_client import QdrantClient

from app.core.config import Settings
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.rag.ingest import formatear_ubicacion
from app.modules.rag.schemas import Fragmento, StatsResponse


class ColeccionNoExiste(LookupError):
    """La colección de Qdrant aún no se ha creado (falta ejecutar la ingesta)."""


class Retriever:
    """Busca los k fragmentos más similares a una consulta."""

    def __init__(self, settings: Settings, embeddings: EmbeddingsClient, qdrant: QdrantClient) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._qdrant = qdrant
        self._coleccion = settings.qdrant_collection

    def _asegurar_existe(self) -> None:
        if not self._qdrant.collection_exists(self._coleccion):
            raise ColeccionNoExiste(
                f"La colección '{self._coleccion}' no existe; ejecuta POST /rag/ingest primero."
            )

    def search(self, q: str, k: int | None = None, min_score: float | None = None) -> list[Fragmento]:
        """Embebe la pregunta y devuelve los top-k fragmentos (por defecto RAG_TOP_K).

        Descarta los fragmentos con score < min_score (por defecto RAG_MIN_SCORE).
        """
        self._asegurar_existe()
        umbral = self._settings.rag_min_score if min_score is None else min_score
        vector = self._embeddings.embed([q])[0]
        resultado = self._qdrant.query_points(
            self._coleccion,
            query=vector,
            limit=k or self._settings.rag_top_k,
            with_payload=True,
        )
        fragmentos = []
        for punto in resultado.points:
            if punto.score < umbral:
                continue
            p = punto.payload or {}
            fragmentos.append(
                Fragmento(
                    documento=p.get("documento", "?"),
                    seccion_pagina=formatear_ubicacion(p.get("pagina"), p.get("seccion")),
                    texto=p.get("texto", ""),
                    score=punto.score,
                )
            )
        return fragmentos

    def stats(self) -> StatsResponse:
        """Número de puntos y documentos distintos en la colección."""
        if not self._qdrant.collection_exists(self._coleccion):
            return StatsResponse(coleccion=self._coleccion, existe=False, puntos=0, documentos=0, nombres_documentos=[])

        puntos = self._qdrant.count(self._coleccion, exact=True).count
        nombres: set[str] = set()
        offset = None
        while True:
            registros, offset = self._qdrant.scroll(
                self._coleccion,
                limit=256,
                offset=offset,
                with_payload=["documento"],
                with_vectors=False,
            )
            nombres.update(r.payload["documento"] for r in registros if r.payload and "documento" in r.payload)
            if offset is None:
                break
        return StatsResponse(
            coleccion=self._coleccion,
            existe=True,
            puntos=puntos,
            documentos=len(nombres),
            nombres_documentos=sorted(nombres),
        )
