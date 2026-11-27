"""DTOs del módulo LLM."""

from pydantic import BaseModel, Field

from app.modules.rag.schemas import Fragmento


class Fuente(BaseModel):
    """Fuente citada en la respuesta."""

    documento: str
    seccion_pagina: str


class RespuestaRAG(BaseModel):
    """Respuesta generada con contexto y las fuentes que realmente cita."""

    respuesta: str
    fuentes: list[Fuente] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Petición del endpoint de prueba /llm/ask."""

    pregunta: str = Field(..., min_length=1)
    k: int = Field(4, ge=1, le=20, description="Fragmentos a recuperar")


class AskResponse(RespuestaRAG):
    """Respuesta del endpoint de prueba /llm/ask."""

    fragmentos: list[Fragmento]
    modelo: str
    latencia_ms: int
