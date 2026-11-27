"""RAG_MIN_SCORE: el retriever descarta fragmentos poco similares y /llm/ask no llama al LLM si no queda ninguno."""

import math

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.deps import get_answer_service, get_retriever
from app.main import app
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.llm.client import LLMClient
from app.modules.llm.prompts import NO_ENCONTRADO
from app.modules.llm.service import AnswerService
from app.modules.rag.retriever import Retriever

COLECCION = "test_min_score"


class EmbeddingFijo(EmbeddingsClient):
    """Toda consulta se embebe como [1, 0]: el score coseno de cada punto es conocido."""

    @property
    def dimension(self) -> int:
        return 2

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def _vector(coseno: float) -> list[float]:
    """Vector unitario cuyo coseno con [1, 0] es `coseno`."""
    return [coseno, math.sqrt(1 - coseno**2)]


def _retriever(**kw) -> Retriever:
    """Qdrant en memoria con tres fragmentos de similitud 0.9, 0.5 y 0.2."""
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(COLECCION, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    qdrant.upsert(
        COLECCION,
        points=[
            models.PointStruct(id=i, vector=_vector(c), payload={"documento": doc, "pagina": i, "texto": doc})
            for i, (doc, c) in enumerate([("alto.pdf", 0.9), ("medio.pdf", 0.5), ("bajo.pdf", 0.2)], start=1)
        ],
    )
    settings = Settings(_env_file=None, qdrant_collection=COLECCION, **kw)
    return Retriever(settings, EmbeddingFijo(), qdrant)


def test_por_defecto_es_040() -> None:
    assert Settings(_env_file=None).rag_min_score == 0.40


@pytest.mark.parametrize("valor", [1.5, -2])
def test_min_score_fuera_de_rango(valor: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_min_score=valor)


def test_retriever_descarta_por_debajo_del_umbral() -> None:
    fragmentos = _retriever().search("q", k=10)
    assert [f.documento for f in fragmentos] == ["alto.pdf", "medio.pdf"]
    assert all(f.score >= 0.40 for f in fragmentos)


def test_retriever_umbral_configurable_y_por_llamada() -> None:
    assert [f.documento for f in _retriever(rag_min_score=0.8).search("q", k=10)] == ["alto.pdf"]
    assert len(_retriever(rag_min_score=0.8).search("q", k=10, min_score=0.0)) == 3
    assert _retriever().search("q", k=10, min_score=0.95) == []


class LLMEspia(LLMClient):
    proveedor = "espia"
    modelo = "espia"

    def __init__(self) -> None:
        self.llamadas = 0

    def generar(self, system, mensajes, temperatura=0.2, max_tokens=1024) -> str:
        self.llamadas += 1
        return "Respuesta [alto.pdf, p. 1]."


@pytest.fixture
def api():
    def _montar(retriever: Retriever, llm: LLMClient) -> TestClient:
        app.dependency_overrides[get_retriever] = lambda: retriever
        app.dependency_overrides[get_answer_service] = lambda: AnswerService(llm)
        return TestClient(app)

    yield _montar
    app.dependency_overrides.clear()


def test_ask_sin_fragmentos_sobre_umbral_no_llama_al_llm(api) -> None:
    llm = LLMEspia()
    resp = api(_retriever(rag_min_score=0.95), llm).post("/llm/ask", json={"pregunta": "algo fuera del corpus"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["respuesta"] == NO_ENCONTRADO
    assert body["fuentes"] == [] and body["fragmentos"] == []
    assert llm.llamadas == 0


def test_ask_solo_usa_fragmentos_sobre_umbral(api) -> None:
    llm = LLMEspia()
    resp = api(_retriever(), llm).post("/llm/ask", json={"pregunta": "q", "k": 3})
    body = resp.json()
    assert [f["documento"] for f in body["fragmentos"]] == ["alto.pdf", "medio.pdf"]
    assert body["fuentes"] == [{"documento": "alto.pdf", "seccion_pagina": "p. 1"}]
    assert llm.llamadas == 1
