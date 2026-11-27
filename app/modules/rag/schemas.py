"""DTOs del módulo RAG."""

from pydantic import BaseModel, Field


class Fragmento(BaseModel):
    """Fragmento recuperado del corpus."""

    documento: str = Field(..., description="Nombre o referencia del documento fuente")
    seccion_pagina: str = Field(..., description="Sección y/o página dentro del documento")
    texto: str
    score: float = Field(..., description="Similitud con la consulta")


class IngestRequest(BaseModel):
    """Petición de ingesta. Si no se indica ruta, se usa CORPUS_DIR."""

    ruta: str | None = None
    recrear_coleccion: bool = False


class IngestResponse(BaseModel):
    """Resultado de la ingesta."""

    documentos: int
    fragmentos: int


class SearchResponse(BaseModel):
    """Resultado de una búsqueda top-k."""

    query: str
    fragmentos: list[Fragmento]
