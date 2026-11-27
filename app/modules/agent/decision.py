"""Lógica de decisión escrita a mano (sin agentes prefabricados).

Cada rama es una regla con id (R1..R5). Se evalúan en orden y gana la primera que aplica;
el id queda en Decision.regla y en la traza, así cada respuesta se puede explicar.
"""

from collections.abc import Sequence

from app.modules.agent.schemas import Accion, Clasificacion, Decision, TipoPregunta
from app.modules.rag.schemas import Fragmento

__all__ = ["Accion", "decidir", "supera_umbral", "UMBRAL_CONFIANZA", "TIPOS_RAG"]

# Por debajo de esta confianza no nos arriesgamos a responder algo que no se preguntó.
UMBRAL_CONFIANZA = 0.5

# Tipos que se responden con el corpus.
TIPOS_RAG = (TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF)

AVISO_NO_CORPUS = "no está en el corpus"


def supera_umbral(fragmentos: Sequence[Fragmento], min_score: float) -> bool:
    """True si algún fragmento tiene score >= RAG_MIN_SCORE."""
    return any(f.score >= min_score for f in fragmentos)


def decidir(clasificacion: Clasificacion, hay_fragmentos_relevantes: bool) -> Decision:
    """Elige la acción a partir de la clasificación y de si el corpus tiene algo relevante."""
    tipo = clasificacion.tipo

    # R1: un cálculo lo resuelve la herramienta, no el LLM: los LLM se equivocan con la aritmética
    # y la herramienta da un resultado exacto y reproducible.
    if tipo == TipoPregunta.CALCULO:
        return Decision(accion=Accion.TOOL, motivo="Pregunta de cálculo: se usa la herramienta de disponibilidad.", regla="R1")

    # R2: saludos y meta-preguntas no necesitan corpus ni herramienta.
    elif tipo == TipoPregunta.DIRECTO:
        return Decision(accion=Accion.DIRECTO, motivo="Saludo o pregunta sobre el asistente.", regla="R2")

    # R3: si el clasificador no está seguro, es mejor pedir que reformule que responder otra cosa.
    # Va después de R1/R2 porque esas clasificaciones vienen de reglas deterministas.
    elif clasificacion.confianza < UMBRAL_CONFIANZA:
        return Decision(
            accion=Accion.ACLARAR,
            motivo=f"Confianza {clasificacion.confianza:.2f} < {UMBRAL_CONFIANZA}: se pide reformular la pregunta.",
            regla="R3",
        )

    # R4: pregunta de teoría/patrón/trade-off y el corpus tiene fragmentos relevantes -> responder citando.
    elif tipo in TIPOS_RAG and hay_fragmentos_relevantes:
        return Decision(
            accion=Accion.RAG, motivo="Hay fragmentos del corpus con score ≥ RAG_MIN_SCORE.", regla="R4"
        )

    # R5: misma pregunta pero el corpus no la cubre -> respuesta directa avisando, para no inventar citas.
    elif tipo in TIPOS_RAG and not hay_fragmentos_relevantes:
        return Decision(
            accion=Accion.DIRECTO,
            motivo=f"Ningún fragmento supera RAG_MIN_SCORE: se responde directo con el aviso '{AVISO_NO_CORPUS}'.",
            regla="R5",
        )

    # Inalcanzable mientras TipoPregunta tenga estos 5 valores; si se añade uno, falla aquí y no en silencio.
    raise ValueError(f"Tipo de pregunta sin regla de decisión: {tipo}")
