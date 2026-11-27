"""Tests del RAG sin servicios reales: Qdrant en memoria, embeddings y PDF falsos."""

import hashlib
import json
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.modules.embeddings.client import EmbeddingsClient, EmbeddingsError, OllamaEmbeddingsClient
from app.modules.rag import ingest as ingest_mod
from app.modules.rag.ingest import Ingestor, Unidad, chunk_id, leer_markdown, limpiar_texto
from app.modules.rag.retriever import ColeccionNoExiste, Retriever
from app.modules.rag.schemas import Omitido

DIM = 8


class FakeEmbeddings(EmbeddingsClient):
    """Vectores deterministas derivados del hash del texto."""

    def __init__(self) -> None:
        self.llamadas: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.llamadas.append(texts)
        return [[b / 255 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:DIM]] for t in texts]


class _PdfObj(dict):
    """Imita un objeto indirecto de pypdf (dict con get_object())."""

    def get_object(self) -> "_PdfObj":
        return self


class FakePage:
    def __init__(self, texto: str, imagenes: bool = False) -> None:
        self._texto = texto
        self._imagenes = imagenes

    def extract_text(self) -> str:
        return self._texto

    def get(self, clave: str):
        if clave == "/Resources" and self._imagenes:
            return _PdfObj({"/XObject": _PdfObj({"/Im0": _PdfObj({"/Subtype": "/Image"})})})
        return None


ADR_REAL = "# ADR-001\n\n## Decisión\n\n" + "Usamos Qdrant como base vectorial por su filtrado de payload. " * 4 + "\n"
ADR_PLANTILLA = "# ADR-002\n\n- Estado: Propuesto\n- Fecha:\n\n## Contexto\n\n## Decisión\n"


@pytest.fixture
def entorno(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    corpus, adr = tmp_path / "corpus", tmp_path / "adr"
    corpus.mkdir()
    adr.mkdir()
    (corpus / "libro.pdf").write_bytes(b"%PDF-falso")
    (corpus / "notas.md").write_text(
        "# Notas\n\nIntro de las notas.\n\n## Vacía\n\n## Disponibilidad\n\n"
        "La disponibilidad es la proporción de tiempo operativo.\n\n```bash\n# no es encabezado\n```\n",
        encoding="utf-8",
    )
    (corpus / "README.md").write_text("# Corpus\n\nInstrucciones de carga.\n", encoding="utf-8")
    (adr / "ADR-001.md").write_text(ADR_REAL, encoding="utf-8")
    (adr / "ADR-002.md").write_text(ADR_PLANTILLA, encoding="utf-8")

    paginas = {
        "libro.pdf": [
            FakePage("ALFA " * 120),  # p.1: ~600 caracteres -> varios chunks
            FakePage("   \n  "),  # p.2: vacía -> omitida
            FakePage("arqui-\ntectura   de   software\ncon saltos"),  # p.3
        ]
    }

    class FakeReader:
        def __init__(self, ruta: Path) -> None:
            self.pages = paginas[Path(ruta).name]

    monkeypatch.setattr(ingest_mod, "PdfReader", FakeReader)

    settings = Settings(
        _env_file=None,
        corpus_dir=corpus,
        adr_dir=adr,
        embeddings_dim=DIM,
        chunk_size=200,
        chunk_overlap=20,
        qdrant_collection="test",
    )
    qdrant = QdrantClient(":memory:")
    embeddings = FakeEmbeddings()
    return settings, qdrant, embeddings


def _puntos(qdrant: QdrantClient) -> list:
    registros, _ = qdrant.scroll("test", limit=1000, with_payload=True)
    return registros


# ---------------------------------------------------------------- unidades


def test_limpiar_texto() -> None:
    assert limpiar_texto("arqui-\ntectura   de\nsoftware\n\nOtro  párrafo") == "arquitectura de software\n\nOtro párrafo"


def test_ids_deterministas() -> None:
    assert chunk_id("a.pdf", 3, 0) == chunk_id("a.pdf", 3, 0)
    assert chunk_id("a.pdf", 3, 0) != chunk_id("a.pdf", 3, 1)
    assert chunk_id("a.pdf", 3, 0) != chunk_id("a.pdf", 4, 0)
    assert chunk_id("a.md", None, 0) != chunk_id("b.md", None, 0)


def test_chunking_no_mezcla_paginas(entorno) -> None:
    settings, qdrant, emb = entorno
    ing = Ingestor(settings, emb, qdrant)
    unidades = [Unidad("d.pdf", 1, None, "A" * 150 + " " + "A" * 150), Unidad("d.pdf", 2, None, "B" * 150)]
    chunks = ing.fragmentar(unidades)

    assert {c.pagina for c in chunks} == {1, 2}
    for c in chunks:
        letra = "A" if c.pagina == 1 else "B"
        assert set(c.texto) <= {letra, " "}, "un chunk mezcla texto de dos páginas"
    # chunk_index reinicia por página
    assert [c.chunk_index for c in chunks if c.pagina == 1] == [0, 1]
    assert [c.chunk_index for c in chunks if c.pagina == 2] == [0]


def test_markdown_secciones(entorno) -> None:
    settings, _, _ = entorno
    unidades, omitidos = leer_markdown(settings.corpus_dir / "notas.md")
    assert [u.seccion for u in unidades] == ["Notas", "Disponibilidad"]
    assert omitidos == [Omitido(documento="notas.md", seccion="Vacía", motivo="vacía")]
    assert all(u.pagina is None for u in unidades)
    assert "# no es encabezado" in unidades[1].texto


# ---------------------------------------------------------------- ingesta end-to-end


def test_ingesta_metadatos_y_resumen(entorno) -> None:
    settings, qdrant, emb = entorno
    resumen = Ingestor(settings, emb, qdrant).ingestar()

    assert resumen.documentos == 3  # libro.pdf, notas.md, ADR-001.md
    assert resumen.paginas == 2  # p.1 y p.3 del PDF
    assert resumen.secciones == 3  # Notas, Disponibilidad, Decisión
    assert resumen.documentos_sin_texto == []
    assert resumen.detalle_omitidos == [
        Omitido(documento="libro.pdf", pagina=2, motivo="vacía"),
        Omitido(documento="README.md", motivo="excluido"),
        Omitido(documento="notas.md", seccion="Vacía", motivo="vacía"),
        Omitido(documento="ADR-001.md", seccion="ADR-001", motivo="vacía"),
        Omitido(documento="ADR-002.md", motivo="muy corta"),
    ]
    assert resumen.omitidos == 5

    info = qdrant.get_collection("test").config.params.vectors
    assert info.size == DIM and info.distance.value == "Cosine"

    puntos = _puntos(qdrant)
    assert len(puntos) == resumen.chunks
    for p in puntos:
        assert set(p.payload) == {"documento", "pagina", "seccion", "chunk_index", "texto"}
        assert str(p.id) == chunk_id(p.payload["documento"], p.payload["pagina"], p.payload["chunk_index"])

    pdf = [p.payload for p in puntos if p.payload["documento"] == "libro.pdf"]
    assert {p["pagina"] for p in pdf} == {1, 3}
    p3 = next(p for p in pdf if p["pagina"] == 3)
    assert p3["texto"] == "arquitectura de software con saltos"
    assert p3["seccion"] is None

    adr = sorted((p.payload for p in puntos if p.payload["documento"] == "ADR-001.md"), key=lambda p: p["chunk_index"])
    assert adr and all(p["seccion"] == "Decisión" and p["pagina"] is None for p in adr)
    assert [p["chunk_index"] for p in adr] == list(range(len(adr)))
    assert len(adr) > 1, "la sección debería ocupar varios chunks"
    for p in adr:  # cada chunk lleva su encabezado y contenido; ninguno es solo el encabezado
        assert p["texto"].startswith("## Decisión\n\n") and len(p["texto"]) > len("## Decisión\n\n")
        assert len(p["texto"]) <= settings.chunk_size
    documentos = {p.payload["documento"] for p in puntos}
    assert "README.md" not in documentos and "ADR-002.md" not in documentos


def test_excluir_y_plantilla_configurables(entorno) -> None:
    settings, qdrant, emb = entorno
    ing = Ingestor(settings, emb, qdrant)
    assert ing.excluido(settings.corpus_dir / "README.md")
    assert not ing.excluido(settings.corpus_dir / "notas.md")
    assert ing.es_plantilla(settings.adr_dir / "ADR-002.md")
    assert not ing.es_plantilla(settings.adr_dir / "ADR-001.md")

    abierto = settings.model_copy(update={"ingest_exclude": ["*/notas.md"], "adr_min_chars": 0})
    resumen = Ingestor(abierto, emb, qdrant).ingestar()
    motivos = {(o.documento, o.motivo) for o in resumen.detalle_omitidos}
    assert ("notas.md", "excluido") in motivos
    assert ("README.md", "excluido") not in motivos
    assert ("ADR-002.md", "muy corta") not in motivos


def test_excluir_retira_documento_ya_indexado(entorno) -> None:
    settings, qdrant, emb = entorno
    Ingestor(settings.model_copy(update={"ingest_exclude": []}), emb, qdrant).ingestar()
    assert any(p.payload["documento"] == "README.md" for p in _puntos(qdrant))
    Ingestor(settings, emb, qdrant).ingestar()
    assert not any(p.payload["documento"] == "README.md" for p in _puntos(qdrant))


def test_pagina_escaneada(entorno, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    settings, qdrant, emb = entorno

    class ConImagen:
        def __init__(self, ruta: Path) -> None:
            self.pages = [FakePage("texto normal"), FakePage("", imagenes=True), FakePage("")]

    monkeypatch.setattr(ingest_mod, "PdfReader", ConImagen)
    resumen = Ingestor(settings, emb, qdrant).ingestar()
    pdf = [o for o in resumen.detalle_omitidos if o.documento == "libro.pdf"]
    assert pdf == [
        Omitido(documento="libro.pdf", pagina=2, motivo="posible escaneada"),
        Omitido(documento="libro.pdf", pagina=3, motivo="vacía"),
    ]
    assert "posible escaneada" in caplog.text


def test_reingesta_no_duplica(entorno) -> None:
    settings, qdrant, emb = entorno
    ing = Ingestor(settings, emb, qdrant)
    primero = ing.ingestar()
    ids_1 = sorted(str(p.id) for p in _puntos(qdrant))
    segundo = ing.ingestar()
    ids_2 = sorted(str(p.id) for p in _puntos(qdrant))
    assert primero.chunks == segundo.chunks
    assert ids_1 == ids_2
    assert ing.ingestar(reset=True).chunks == primero.chunks
    assert len(_puntos(qdrant)) == primero.chunks


def test_pdf_sin_texto(entorno, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    settings, qdrant, emb = entorno

    class Escaneado:
        def __init__(self, ruta: Path) -> None:
            self.pages = [FakePage(""), FakePage("")]

    monkeypatch.setattr(ingest_mod, "PdfReader", Escaneado)
    resumen = Ingestor(settings, emb, qdrant).ingestar()
    assert resumen.documentos_sin_texto == ["libro.pdf"]
    assert "escaneado" in caplog.text


# ---------------------------------------------------------------- búsqueda


def test_search_y_stats(entorno) -> None:
    settings, qdrant, emb = entorno
    retriever = Retriever(settings, emb, qdrant)
    with pytest.raises(ColeccionNoExiste):
        retriever.search("hola")
    assert retriever.stats().existe is False

    Ingestor(settings, emb, qdrant).ingestar()
    texto_exacto = next(
        p.payload["texto"] for p in _puntos(qdrant)
        if p.payload["documento"] == "ADR-001.md" and p.payload["chunk_index"] == 0
    )
    resultados = retriever.search(texto_exacto, k=3)
    assert len(resultados) == 3
    assert resultados[0].documento == "ADR-001.md"
    assert resultados[0].seccion_pagina == "§ Decisión"
    assert resultados[0].score == pytest.approx(1.0, abs=1e-4)

    stats = retriever.stats()
    assert stats.documentos == 3
    assert stats.nombres_documentos == ["ADR-001.md", "libro.pdf", "notas.md"]
    assert stats.puntos == len(_puntos(qdrant))


# ---------------------------------------------------------------- cliente Ollama


def _ollama(handler) -> OllamaEmbeddingsClient:
    return OllamaEmbeddingsClient("http://ollama:11434", "bge-m3", 3, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_ollama_embed_por_lotes() -> None:
    tamanos = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/api/embed" and body["model"] == "bge-m3"
        tamanos.append(len(body["input"]))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(body["input"])})

    vectores = _ollama(handler).embed([f"t{i}" for i in range(40)])
    assert len(vectores) == 40
    assert tamanos == [16, 16, 8]


def test_ollama_dimension_incorrecta() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    with pytest.raises(EmbeddingsError, match="EMBEDDINGS_DIM=3"):
        _ollama(handler).embed(["x"])
