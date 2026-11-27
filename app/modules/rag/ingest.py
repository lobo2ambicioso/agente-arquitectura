"""Ingesta del corpus: carga, limpieza, fragmentación, embeddings e indexación en Qdrant.

Uso por CLI (mismo efecto que POST /rag/ingest):
    python -m app.modules.rag.ingest [--reset]
"""

import argparse
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.rag.schemas import IngestResponse, Omitido

TipoFuente = Literal["pdf", "md", "adr"]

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
    encabezado: str | None = None
    """Línea de encabezado Markdown ("## Decisión"); se antepone a cada chunk de la sección."""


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


@dataclass
class ResultadoArchivo:
    """Resumen de la ingesta de un documento (Ingestor.ingestar_archivo)."""

    documento: str
    chunks: int = 0
    paginas: int = 0
    secciones: int = 0
    sin_texto: bool = False
    omitidos: list[Omitido] = field(default_factory=list)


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


def pagina_tiene_imagenes(page: object) -> bool:
    """True si los recursos de la página incluyen algún XObject de tipo /Image.

    Inspecciona el diccionario sin decodificar las imágenes (más barato que page.images).
    """
    try:
        recursos = page.get("/Resources")  # type: ignore[attr-defined]
        recursos = recursos.get_object() if recursos is not None else None
        xobjects = recursos.get("/XObject") if recursos is not None else None
        if xobjects is None:
            return False
        xobjects = xobjects.get_object()
        return any(xobjects[n].get_object().get("/Subtype") == "/Image" for n in xobjects)
    except Exception:  # PDF malformado o página sin diccionario: no bloquea la ingesta
        return False


def leer_pdf(ruta: Path) -> tuple[list[Unidad], list[Omitido]]:
    """Lee un PDF página por página (base 1). Devuelve (unidades con texto, páginas omitidas).

    Una página sin texto pero con imágenes se marca "posible escaneada" (requiere OCR).
    """
    reader = PdfReader(ruta)
    unidades: list[Unidad] = []
    omitidos: list[Omitido] = []
    for numero, page in enumerate(reader.pages, start=1):
        texto = limpiar_texto(page.extract_text() or "")
        if texto:
            unidades.append(Unidad(ruta.name, numero, None, texto))
            continue
        if pagina_tiene_imagenes(page):
            logger.warning("%s p. %d: sin texto pero con imágenes (posible escaneada)", ruta.name, numero)
            omitidos.append(Omitido(documento=ruta.name, pagina=numero, motivo="posible escaneada"))
        else:
            omitidos.append(Omitido(documento=ruta.name, pagina=numero, motivo="vacía"))
    if not unidades:
        logger.warning("El PDF %s no tiene texto extraíble (¿escaneado? requiere OCR)", ruta.name)
    return unidades, omitidos


def texto_real_markdown(texto: str) -> str:
    """Texto de un Markdown sin líneas de encabezado ni espacios sobrantes (para detectar plantillas)."""
    lineas = [ln for ln in texto.splitlines() if not _HEADING_RE.match(ln)]
    return re.sub(r"\s+", " ", " ".join(lineas)).strip()


def leer_markdown(ruta: Path) -> tuple[list[Unidad], list[Omitido]]:
    """Divide un Markdown en secciones por encabezado. Devuelve (secciones con contenido, secciones vacías).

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
    omitidos: list[Omitido] = []
    for seccion, lineas in secciones:
        cuerpo = lineas[1:] if seccion is not None else lineas
        if not "\n".join(cuerpo).strip():
            if seccion is not None:
                omitidos.append(Omitido(documento=ruta.name, seccion=seccion, motivo="vacía"))
            continue
        unidades.append(
            Unidad(
                ruta.name,
                None,
                seccion,
                limpiar_texto("\n".join(cuerpo), unir_lineas=False),
                encabezado=lineas[0].strip() if seccion is not None else None,
            )
        )
    return unidades, omitidos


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
    def fuentes(self) -> list[tuple[Path, TipoFuente]]:
        """corpus/*.pdf, corpus/*.md y docs/adr/*.md, en orden estable (incluye los excluidos)."""
        corpus, adr = self._settings.corpus_dir, self._settings.adr_dir
        rutas: list[tuple[Path, TipoFuente]] = [
            *((r, "pdf") for r in sorted(corpus.glob("*.pdf"))),
            *((r, "md") for r in sorted(corpus.glob("*.md"))),
            *((r, "adr") for r in sorted(adr.glob("*.md"))),
        ]
        return [(r, t) for r, t in rutas if r.is_file()]

    def excluido(self, ruta: Path) -> bool:
        """True si la ruta coincide con algún patrón de INGEST_EXCLUDE (comparado desde la derecha)."""
        return any(ruta.match(patron) for patron in self._settings.ingest_exclude)

    def es_plantilla(self, ruta: Path) -> bool:
        """True si el Markdown tiene menos de ADR_MIN_CHARS de texto real (sin encabezados)."""
        return len(texto_real_markdown(ruta.read_text(encoding="utf-8"))) < self._settings.adr_min_chars

    # ------------------------------------------------------------------ chunking
    def fragmentar(self, unidades: list[Unidad]) -> list[Chunk]:
        """Divide cada unidad por separado (nunca mezcla páginas ni secciones).

        chunk_index es correlativo por (documento, pagina): en Markdown (pagina=None)
        recorre todo el documento, así el ID sigue siendo único.
        """
        contadores: dict[tuple[str, int | None], int] = {}
        chunks: list[Chunk] = []
        for u in unidades:
            prefijo = f"{u.encabezado}\n\n" if u.encabezado else ""
            splitter = self._splitter
            if prefijo:
                # El encabezado va en cada chunk de la sección; se descuenta para no superar CHUNK_SIZE.
                size = max(self._settings.chunk_size - len(prefijo), 100)
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=size, chunk_overlap=min(self._settings.chunk_overlap, size // 2)
                )
            for cuerpo in splitter.split_text(u.texto):
                texto = prefijo + cuerpo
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

    def eliminar_documento(self, documento: str) -> None:
        """Elimina todos los chunks de un documento (por nombre de archivo)."""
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
                points=[models.PointStruct(id=c.id, vector=v, payload=c.payload()) for c, v in zip(lote, vectores, strict=True)],
                wait=True,
            )
            total += len(lote)
        return total

    # ------------------------------------------------------------------ orquestación
    def ingestar_archivo(self, ruta: Path, tipo: TipoFuente | None = None) -> ResultadoArchivo:
        """Reindexa UN documento: borra sus chunks previos y vuelve a insertarlos (ingesta incremental).

        Siempre borra primero: así un documento recién excluido o vaciado desaparece del índice.
        `tipo` se deduce de la extensión si no se indica (.pdf -> pdf; .md en ADR_DIR -> adr; si no, md).
        """
        if tipo is None:
            tipo = "pdf" if ruta.suffix.lower() == ".pdf" else ("adr" if ruta.parent == self._settings.adr_dir else "md")
        resultado = ResultadoArchivo(documento=ruta.name)
        self.eliminar_documento(ruta.name)
        if self.excluido(ruta):
            logger.info("Excluido por INGEST_EXCLUDE: %s", ruta)
            resultado.omitidos.append(Omitido(documento=ruta.name, motivo="excluido"))
            return resultado
        if tipo == "adr" and self.es_plantilla(ruta):
            logger.info("ADR omitido (plantilla, < %d caracteres): %s", self._settings.adr_min_chars, ruta.name)
            resultado.omitidos.append(Omitido(documento=ruta.name, motivo="muy corta"))
            return resultado

        if tipo == "pdf":
            unidades, omitidos_doc = leer_pdf(ruta)
            resultado.sin_texto = not unidades
            resultado.paginas = len(unidades)
        else:
            unidades, omitidos_doc = leer_markdown(ruta)
            resultado.secciones = len(unidades)
        resultado.omitidos.extend(omitidos_doc)

        chunks = self.fragmentar(unidades)
        if chunks:
            resultado.chunks = self.indexar(chunks)
            logger.info("Indexado %s: %d unidades, %d chunks", ruta.name, len(unidades), len(chunks))
        return resultado

    def ingestar(self, reset: bool = False) -> IngestResponse:
        """Lee todas las fuentes, fragmenta, indexa y devuelve el resumen."""
        inicio = time.perf_counter()
        self.asegurar_coleccion(reset)

        documentos = paginas = secciones = total_chunks = 0
        sin_texto: list[str] = []
        detalle: list[Omitido] = []
        for ruta, tipo in self.fuentes():
            r = self.ingestar_archivo(ruta, tipo)
            paginas += r.paginas
            secciones += r.secciones
            detalle.extend(r.omitidos)
            if r.sin_texto:
                sin_texto.append(r.documento)
            if r.chunks:
                total_chunks += r.chunks
                documentos += 1

        return IngestResponse(
            documentos=documentos,
            paginas=paginas,
            secciones=secciones,
            chunks=total_chunks,
            omitidos=len(detalle),
            documentos_sin_texto=sin_texto,
            detalle_omitidos=detalle,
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
