"""Tests HTTP del router RAG con Qdrant en memoria y embeddings falsos."""

from collections import Counter
from unittest.mock import MagicMock

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.core.deps import get_ingestor, get_retriever
from app.main import app
from app.modules.rag.ingest import Ingestor
from app.modules.rag.retriever import Retriever
from app.modules.rag.router import router as rag_router
from app.modules.rag.schemas import Fragmento
from tests.test_rag import entorno  # noqa: F401  (fixture)


def test_rag_sin_rutas_duplicadas() -> None:
    rutas = [r for r in rag_router.routes if isinstance(r, APIRoute)]
    pares = [(m, r.path) for r in rutas for m in r.methods]
    assert sorted(pares) == [("GET", "/rag/search"), ("GET", "/rag/stats"), ("POST", "/rag/ingest")]
    assert all(n == 1 for n in Counter(pares).values())
    nombres = [r.endpoint.__name__ for r in rutas]
    assert len(nombres) == len(set(nombres)), "hay handlers con el mismo nombre"
    search = next(r for r in rutas if r.path == "/rag/search")
    assert search.response_model == list[Fragmento]
    # y la app publica exactamente esas operaciones RAG
    paths = app.openapi()["paths"]
    assert {p: sorted(v) for p, v in paths.items() if p.startswith("/rag")} == {
        "/rag/ingest": ["post"], "/rag/search": ["get"], "/rag/stats": ["get"],
    }


def test_search_devuelve_fragmentos(entorno) -> None:  # noqa: F811
    settings, qdrant, emb = entorno
    Ingestor(settings, emb, qdrant).ingestar()
    app.dependency_overrides[get_retriever] = lambda: Retriever(settings, emb, qdrant)
    try:
        resp = TestClient(app).get("/rag/search", params={"q": "qué es la disponibilidad", "k": 3})
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, list) and len(body) == 3
    for frag in body:
        assert set(frag) == {"documento", "seccion_pagina", "texto", "score"}
        assert isinstance(frag["documento"], str) and frag["documento"]
        assert isinstance(frag["seccion_pagina"], str) and frag["seccion_pagina"]
        assert isinstance(frag["texto"], str) and frag["texto"]
        assert isinstance(frag["score"], float)
    assert "chunks" not in resp.text and "detalle_omitidos" not in resp.text


def test_get_no_ejecuta_ingest() -> None:
    ingestor = MagicMock()
    app.dependency_overrides[get_ingestor] = lambda: ingestor
    try:
        resp = TestClient(app).get("/rag/ingest")
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 405
    ingestor.ingestar.assert_not_called()
