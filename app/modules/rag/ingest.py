"""Ingesta del corpus: carga, limpieza, fragmentación, embeddings e indexación en Qdrant.

Uso por CLI (mismo efecto que POST /rag/ingest):
    python -m app.modules.rag.ingest [--reset]
"""

import argparse
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.rag.schemas import IngestResponse

logger = logging.getLogger(__name__)

NAMESPACE_CHUNKS = uuid.uuid5(uuid.NAMESPACE_URL, "agente-arquitectura/rag/chunks")
"""Namespace fijo para los uuid5 de los chunks: mismo documento|pagina|chunk_index -> mismo ID."""

UPSERT_BATCH = 64

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Unidad:
    """Unidad mínima de texto que nunca se mezcla con otra: una página de PDF o una sección Markdown."""

    documento: str
    pagina: int | None
    seccion: str | None
    texto: str


@dataclass(frozen=True)
class Chunk:
    """Fragmento listo para indexar."""

    id: str
    documento: str
    pagina: int | None
    seccion: str | None
    chunk_index: int
    texto: str

    def payload(self) -> dict:
        return {
            "documento": self.documento,
            "pagina": self.pagina,
            "seccion": self.seccion,
            "chunk_index": self.chunk_index,
            "texto": self.texto,
        }


def chunk_id(documento: str, pagina: int | None, chunk_index: int) -> str:
    """ID determinista uuid5 de "documento|pagina|chunk_index"."""
    pagina_str = "" if pagina is None else str(pagina)
    return str(uuid.uuid5(NAMESPACE_CHUNKS, f"{documento}|{pagina_str}|{chunk_index}"))


def limpiar_texto(texto: str, unir_lineas: bool = True) -> str:
    """Normaliza el texto extraído.

    - Une palabras cortadas con guion al final de línea ("arqui-\\ntectura" -> "arquitectura").
    - Con unir_lineas, los saltos simples pasan a espacio y se conservan los párrafos (línea vacía).
    - Colapsa espacios múltiples y elimina espacios al principio/fin de línea.
    """
    texto = texto.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    texto = re.sub(r"(\w)-[ \t]*\n[ \t]*(\w)", r"\1\2", texto)
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r" *\n *", "\n", texto)
    if unir_lineas:
        texto = re.sub(r"\n{2,}", " ", texto)  # marca temporal de párrafo
        texto = texto.replace("\n", " ").replace(" ", "\n\n")
        texto = re.sub(r" {2,}", " ", texto)
    else:
        texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def leer_pdf(ruta: Path) -> tuple[list[Unidad], int]:
    """Lee un PDF página por página (base 1). Devuelve (unidades con texto, páginas vacías)."""
    reader = PdfReader(ruta)
    unidades: list[Unidad] = []
    vacias = 0
    for numero, page in enumerate(reader.pages, start=1):
        texto = limpiar_texto(page.extract_text() or "")
        if not texto:
            vacias += 1
            continue
        unidades.append(Unidad(ruta.name, numero, None, texto))
    if not unidades:
        logger.warning("El PDF %s no tiene texto extraíble (¿escaneado? requiere OCR)", ruta.name)
    return unidades, vacias


def leer_markdown(ruta: Path) -> tuple[list[Unidad], int]:
    """Divide un Markdown en secciones por encabezado. Devuelve (secciones con contenido, vacías).

    La sección de cada unidad es el último encabezado visto; el texto incluye esa línea de
    encabezado para dar contexto. Se ignoran los '#' dentro de bloques de código.
    """
    secciones: list[tuple[str | None, list[str]]] = [(None, [])]
    en_codigo = False
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if _FENCE_RE.match(linea):
            en_codigo = not en_codigo
        m = None if en_codigo else _HEADING_RE.match(linea)
        if m:
            secciones.append((m.group(2).strip(), [linea]))
        else:
            secciones[-1][1].append(linea)

    unidades: list[Unidad] = []
    vacias = 0
    for seccion, lineas in secciones:
        cuerpo = lineas[1:] if seccion is not None else lineas
        if not "\n".join(cuerpo).strip():
            if seccion is not None:
                vacias += 1
            continue
        unidades.append(Unidad(ruta.name, None, seccion, limpiar_texto("\n".join(lineas), unir_lineas=False)))
    return unidades, vacias


def formatear_ubicacion(pagina: int | None, seccion: str | None) -> str:
    """'p. 12', '§ Decisión', 'p. 3 · § Intro' o '—'."""
    partes = []
    if pagina is not None:
        partes.append(f"p. {pagina}")
    if seccion:
        partes.append(f"§ {seccion}")
    return " · ".join(partes) or "—"


class Ingestor:
    """Carga documentos, los fragmenta y los indexa en Qdrant."""

    def __init__(self, settings: Settings, embeddings: EmbeddingsClient, qdrant: QdrantClient) -> None:
        if settings.chunk_overlap >= settings.chunk_size:
            raise ValueError("CHUNK_OVERLAP debe ser menor que CHUNK_SIZE")
        self._settings = settings
        self._embeddings = embeddings
        self._qdrant = qdrant
        self._coleccion = settings.qdrant_collection
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    # ------------------------------------------------------------------ fuentes
    def fuentes(self) -> list[Path]:
        """corpus/*.pdf, corpus/*.md y docs/adr/*.md, en orden estable."""
        corpus, adr = self._settings.corpus_dir, self._settings.adr_dir
        rutas = [*sorted(corpus.glob("*.pdf")), *sorted(corpus.glob("*.md")), *sorted(adr.glob("*.md"))]
        return [r for r in rutas if r.is_file()]

    # ------------------------------------------------------------------ chunking
    def fragmentar(self, unidades: list[Unidad]) -> list[Chunk]:
        """Divide cada unidad por separado (nunca mezcla páginas ni secciones).

        chunk_index es correlativo por (documento, pagina): en Markdown (pagina=None)
        recorre todo el documento, así el ID sigue siendo único.
        """
        contadores: dict[tuple[str, int | None], int] = {}
        chunks: list[Chunk] = []
        for u in unidades:
            for texto in self._splitter.split_text(u.texto):
                clave = (u.documento, u.pagina)
                idx = contadores.get(clave, 0)
                contadores[clave] = idx + 1
                chunks.append(Chunk(chunk_id(u.documento, u.pagina, idx), u.documento, u.pagina, u.seccion, idx, texto))
        return chunks

    # ------------------------------------------------------------------ qdrant
    def asegurar_coleccion(self, reset: bool = False) -> None:
        """Crea QDRANT_COLLECTION (size=EMBEDDINGS_DIM, Cosine) si no existe; con reset la recrea."""
        dim = self._settings.embeddings_dim
        if self._embeddings.dimension != dim:
            raise ValueError(f"EmbeddingsClient.dimension={self._embeddings.dimension} != EMBEDDINGS_DIM={dim}")

        existe = self._qdrant.collection_exists(self._coleccion)
        if existe and reset:
            logger.info("Borrando colección %s (reset)", self._coleccion)
            self._qdrant.delete_collection(self._coleccion)
            existe = False
        if not existe:
            logger.info("Creando colección %s (dim=%d, Cosine)", self._coleccion, dim)
            self._qdrant.create_collection(
                self._coleccion,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            self._qdrant.create_payload_index(self._coleccion, "documento", models.PayloadSchemaType.KEYWORD)
            return

        actual = self._qdrant.get_collection(self._coleccion).config.params.vectors
        size = actual.size if isinstance(actual, models.VectorParams) else None
        if size != dim:
            raise ValueError(
                f"La colección '{self._coleccion}' tiene vectores de tamaño {size} y EMBEDDINGS_DIM={dim}. "
                "Ejecuta la ingesta con reset=true."
            )

    def _borrar_documento(self, documento: str) -> None:
        """Elimina los chunks previos de un documento (evita restos si ahora tiene menos chunks)."""
        self._qdrant.delete(
            self._coleccion,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="documento", match=models.MatchValue(value=documento))]
                )
            ),
        )

    def indexar(self, chunks: list[Chunk]) -> int:
        """Calcula embeddings y hace upsert por lotes. Devuelve el número de puntos escritos."""
        total = 0
        for i in range(0, len(chunks), UPSERT_BATCH):
            lote = chunks[i : i + UPSERT_BATCH]
            vectores = self._embeddings.embed([c.texto for c in lote])
            self._qdrant.upsert(
                self._coleccion,
                points=[models.PointStruct(id=c.id, vector=v, payload=c.payload()) for c, v in zip(lote, vectores)],
                wait=True,
            )
            total += len(lote)
        return total

    # ------------------------------------------------------------------ orquestación
    def ingestar(self, reset: bool = False) -> IngestResponse:
        """Lee todas las fuentes, fragmenta, indexa y devuelve el resumen."""
        inicio = time.perf_counter()
        self.asegurar_coleccion(reset)

        documentos = paginas = secciones = total_chunks = omitidos = 0
        sin_texto: list[str] = []
        for ruta in self.fuentes():
            if ruta.suffix.lower() == ".pdf":
                unidades, vacias = leer_pdf(ruta)
                if not unidades:
                    sin_texto.append(ruta.name)
                paginas += len(unidades)
            else:
                unidades, vacias = leer_markdown(ruta)
                secciones += len(unidades)
            omitidos += vacias

            chunks = self.fragmentar(unidades)
            self._borrar_documento(ruta.name)
            if not chunks:
                continue
            total_chunks += self.indexar(chunks)
            documentos += 1
            logger.info("Indexado %s: %d unidades, %d chunks", ruta.name, len(unidades), len(chunks))

        return IngestResponse(
            documentos=documentos,
            paginas=paginas,
            secciones=secciones,
            chunks=total_chunks,
            omitidos=omitidos,
            documentos_sin_texto=sin_texto,
            duracion_s=round(time.perf_counter() - inicio, 2),
        )


def main(argv: list[str] | None = None) -> None:
    """CLI: python -m app.modules.rag.ingest [--reset]."""
    from app.core.config import get_settings
    from app.core.deps import get_embeddings_client, get_ingestor, get_qdrant_client

    parser = argparse.ArgumentParser(description="Ingesta del corpus en Qdrant")
    parser.add_argument("--reset", action="store_true", help="Borra y recrea la colección")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    ingestor = get_ingestor(settings, get_embeddings_client(settings), get_qdrant_client(settings))
    print(ingestor.ingestar(reset=args.reset).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
