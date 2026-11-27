"""Prompts del módulo LLM."""

from collections.abc import Sequence

from app.modules.rag.schemas import Fragmento

NO_ENCONTRADO = "No encuentro esto en el corpus"

SYSTEM_PROMPT_RAG = f"""Eres un asistente experto en arquitectura de software.

Reglas obligatorias:
1. Responde SOLO con la información de los fragmentos que se te dan. No uses conocimiento externo ni inventes datos.
2. Cita cada afirmación con su fuente en el formato [documento, ubicación], copiando el nombre del documento y la ubicación exactamente como aparecen en el fragmento. Ejemplos: [patrones.pdf, p. 12], [adr-001.md, § Decisión].
3. Si los fragmentos no bastan para responder, contesta exactamente: "{NO_ENCONTRADO}".
4. Responde en español, de forma breve y directa (es para Telegram): como máximo 3 párrafos cortos o una lista corta. Sin títulos ni tablas.
"""


def build_rag_mensajes(pregunta: str, fragmentos: Sequence[Fragmento]) -> list[dict[str, str]]:
    """Construye el mensaje de usuario con los fragmentos numerados (documento y ubicación) y la pregunta."""
    bloques = [
        f"[{i}] documento: {f.documento} | ubicación: {f.seccion_pagina}\n{f.texto.strip()}"
        for i, f in enumerate(fragmentos, start=1)
    ]
    contenido = "Fragmentos del corpus:\n\n" + "\n\n".join(bloques) + f"\n\nPregunta: {pregunta.strip()}"
    return [{"role": "user", "content": contenido}]
