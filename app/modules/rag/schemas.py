"""DTOs del módulo RAG."""

from typing import Literal

from pydantic import BaseModel, Field

MotivoOmision = Literal["vacía", "muy corta", "excluido", "posible escaneada"]


class Omitido(BaseModel):
    """Documento, página o sección que no se indexó."""

    documento: str
    pagina: int | None = None
    seccion: str | None = None
    motivo: MotivoOmision


class Fragmento(BaseModel):
    """Fragmento recuperado del corpus."""

    documento: str = Field(..., description="Nombre del archivo fuente")
    seccion_pagina: str = Field(..., description='Ubicación en el documento, p. ej. "p. 12" o "§ Decisión"')
    texto: str
    score: float = Field(..., description="Similitud coseno con la consulta")


class IngestRequest(BaseModel):
    """Petición de ingesta (body opcional)."""

    reset: bool = Field(False, description="Borra y recrea la colección antes de ingerir")


class IngestResponse(BaseModel):
    """Resumen de la ingesta."""

    documentos: int = Field(..., description="Documentos con al menos un chunk indexado")
    paginas: int = Field(..., description="Páginas de PDF con texto")
    secciones: int = Field(..., description="Secciones Markdown con contenido")
    chunks: int
    omitidos: int = Field(..., description="Número de entradas en detalle_omitidos")
    documentos_sin_texto: list[str] = Field(default_factory=list, description="PDFs sin texto (¿escaneados?)")
    detalle_omitidos: list[Omitido] = Field(default_factory=list)
    duracion_s: float


class StatsResponse(BaseModel):
    """Estado de la colección."""

    coleccion: str
    existe: bool
    puntos: int
    documentos: int
    nombres_documentos: list[str]
