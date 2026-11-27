"""DTOs del módulo LLM."""

from pydantic import BaseModel, Field

from app.modules.rag.schemas import Fragmento


class Fuente(BaseModel):
    """Fuente citada en la respuesta."""

    documento: str
    seccion_pagina: str


class InfoGeneracion(BaseModel):
    """Metadatos de una llamada al LLM (para depuración)."""

    finish_reason: str | None = None
    tokens_entrada: int | None = None
    tokens_salida: int | None = None
    tokens_razonamiento: int | None = None


class Generacion(InfoGeneracion):
    """Texto generado por el LLM junto con sus metadatos."""

    texto: str


class RespuestaRAG(BaseModel):
    """Respuesta generada con contexto y las fuentes que realmente cita."""

    respuesta: str
    fuentes: list[Fuente] = Field(default_factory=list)
    # None si no se llamó al LLM (p. ej. sin fragmentos). No se serializa en /llm/ask salvo ?debug=true.
    generacion: InfoGeneracion | None = Field(default=None, exclude=True)


class AskRequest(BaseModel):
    """Petición del endpoint de prueba /llm/ask."""

    pregunta: str = Field(..., min_length=1)
    k: int = Field(4, ge=1, le=20, description="Fragmentos a recuperar")


class AskResponse(RespuestaRAG):
    """Respuesta del endpoint de prueba /llm/ask."""

    fragmentos: list[Fragmento]
    modelo: str
    latencia_ms: int
    debug: InfoGeneracion | None = Field(None, description="Solo con ?debug=true: finish_reason y tokens")
