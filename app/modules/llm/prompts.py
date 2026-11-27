"""Prompts del módulo LLM."""

from collections.abc import Sequence

from app.modules.fewshot.schemas import EjemploFewShot
from app.modules.rag.schemas import Fragmento

NO_ENCONTRADO = "No encuentro esto en el corpus"

SYSTEM_PROMPT_RAG = f"""Eres un asistente experto en arquitectura de software.

Reglas obligatorias:
1. Responde SOLO con la información de los fragmentos que se te dan. No uses conocimiento externo ni inventes datos.
2. Los fragmentos pueden estar en inglés u otro idioma: tradúcelos y sintetízalos al español. No copies párrafos en inglés.
3. Responde siempre que algún fragmento contenga la idea que se pregunta, aunque use otras palabras, sinónimos o la exprese de forma indirecta. Si solo cubre parte de la pregunta, responde esa parte y di qué falta.
4. Cita cada afirmación con su fuente en el formato [documento, ubicación], copiando el nombre del documento y la ubicación exactamente como aparecen en el fragmento. Ejemplos: [patrones.pdf, p. 12], [adr-001.md, § Decisión].
5. Contesta exactamente "{NO_ENCONTRADO}" solo si ningún fragmento trata el tema de la pregunta.
6. Responde en español, de forma breve y directa (es para Telegram): como máximo 3 párrafos cortos o una lista corta. Sin títulos ni tablas.
"""


PREFIJO_EJEMPLO = (
    "Ejemplo de una pregunta parecida ya respondida. Imita su estilo, estructura y forma de citar; "
    "su contenido NO es fuente para la pregunta real.\nPregunta: "
)


def mensajes_fewshot(ejemplos: Sequence[EjemploFewShot]) -> list[dict[str, str]]:
    """Cada ejemplo como un par user/assistant, para insertarlo antes de la pregunta real."""
    mensajes: list[dict[str, str]] = []
    for e in ejemplos:
        mensajes += [
            {"role": "user", "content": PREFIJO_EJEMPLO + e.pregunta.strip()},
            {"role": "assistant", "content": e.respuesta_ideal.strip()},
        ]
    return mensajes


def build_rag_mensajes(
    pregunta: str, fragmentos: Sequence[Fragmento], ejemplos: Sequence[EjemploFewShot] = ()
) -> list[dict[str, str]]:
    """[pares few-shot...] + mensaje de usuario con los fragmentos numerados (documento y ubicación) y la pregunta."""
    bloques = [
        f"[{i}] documento: {f.documento} | ubicación: {f.seccion_pagina}\n{f.texto.strip()}"
        for i, f in enumerate(fragmentos, start=1)
    ]
    contenido = "Fragmentos del corpus:\n\n" + "\n\n".join(bloques) + f"\n\nPregunta: {pregunta.strip()}"
    return [*mensajes_fewshot(ejemplos), {"role": "user", "content": contenido}]
