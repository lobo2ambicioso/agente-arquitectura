"""Clasificación del tipo de pregunta: primero reglas deterministas, después el LLM.

Las reglas van primero porque son gratis, instantáneas y explicables. Solo cubren los
casos inequívocos (cálculo con números y saludos); lo demás lo decide el LLM.
"""

import json
import logging
import re
import unicodedata

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.modules.agent.schemas import Clasificacion, TipoPregunta
from app.modules.llm.client import LLMClient

logger = logging.getLogger(__name__)

__all__ = ["Classifier", "TipoPregunta", "normalizar", "extraer_json"]


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes: 'Réplicas' -> 'replicas'."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return " ".join(sin_tildes.lower().split())


# ---------------------------------------------------------------- reglas

# CALCULO necesita las dos cosas: un número y una palabra del dominio de disponibilidad.
_NUMERO = re.compile(r"\d")
_PALABRAS_CALCULO = re.compile(
    r"\b(disponibilidad(es)?|uptime|mtbf|mttr|replicas?|nueves?|serie|paralelo)\b"
)

# DIRECTO: el mensaje entero es saludo/agradecimiento (no "hola, ¿qué es ATAM?") ...
_PALABRAS_SALUDO = {
    "hola", "buenas", "buenos", "dias", "tardes", "noches", "hey", "saludos",
    "gracias", "muchas", "mil", "ok", "vale", "perfecto", "genial", "adios", "chao",
    "hasta", "luego", "pronto", "por", "la", "tu", "ayuda",
}
# ... o una meta-pregunta sobre el propio bot.
_META = re.compile(
    r"que (puedes|sabes) hacer|quien eres|que eres|como funcionas|para que sirves"
    r"|en que (me )?(puedes|podes) ayudar|que haces"
)


def clasificar_por_reglas(texto: str) -> Clasificacion | None:
    """Devuelve la clasificación si una regla aplica; None si hay que preguntar al LLM."""
    t = normalizar(texto)

    if _NUMERO.search(t) and (m := _PALABRAS_CALCULO.search(t)):
        return Clasificacion(
            tipo=TipoPregunta.CALCULO,
            confianza=1.0,
            razon=f"Regla de cálculo: contiene números y la palabra '{m.group(0)}'.",
            origen="reglas",
        )

    palabras = re.findall(r"[a-z]+", t)
    if palabras and all(p in _PALABRAS_SALUDO for p in palabras):
        return Clasificacion(
            tipo=TipoPregunta.DIRECTO, confianza=1.0, razon="Regla directa: saludo o agradecimiento.", origen="reglas"
        )
    if m := _META.search(t):
        return Clasificacion(
            tipo=TipoPregunta.DIRECTO,
            confianza=1.0,
            razon=f"Regla directa: meta-pregunta sobre el bot ('{m.group(0)}').",
            origen="reglas",
        )
    return None


# ---------------------------------------------------------------- LLM

# El LLM solo elige entre estos 3. CALCULO y DIRECTO los deciden únicamente las reglas de arriba:
# así R1/R2 son siempre deterministas, y lo dudoso (fuera de tema, incompleto) cae en R3 por baja confianza
# en vez de colarse como "directo".
TIPOS_LLM = (TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF)

SYSTEM_PROMPT_CLASIFICADOR = """Clasificas preguntas sobre arquitectura de software en UNO de estos tipos:

- conceptual: definiciones o teoría de un concepto.
  Ejemplos: "¿Qué es ATAM?", "¿Qué significa acoplamiento?"
- patron: un patrón o estilo arquitectónico concreto, cómo funciona y cuándo usarlo.
  Ejemplos: "¿Cuándo usar CQRS?", "¿Para qué sirve el patrón Circuit Breaker?"
- tradeoff: comparar dos o más opciones, o atributos de calidad entre sí, para un contexto.
  Ejemplos: "Monolito vs microservicios para un equipo de 3", "¿Priorizo consistencia o disponibilidad en un carrito de compra?"

Responde SOLO con un objeto JSON, sin texto alrededor ni bloques de código:
{"tipo": "<conceptual|patron|tradeoff>", "confianza": <número 0-1>, "razon": "<por qué es ese tipo, una frase en español; no respondas la pregunta>"}

"confianza" mide lo seguro que estás. Si la pregunta es ambigua, está incompleta, depende de un contexto que no tienes o no trata de arquitectura de software, elige igualmente el tipo más cercano y usa una confianza menor que 0.5."""

# Si el LLM falla dos veces: CONCEPTUAL con confianza 0.3 -> la decisión (R3) pedirá reformular.
CONFIANZA_FALLBACK = 0.3


class _SalidaLLM(BaseModel):
    tipo: TipoPregunta
    confianza: float = Field(..., ge=0.0, le=1.0)
    razon: str = Field(..., min_length=1)

    @field_validator("tipo")
    @classmethod
    def _solo_tipos_llm(cls, v: TipoPregunta) -> TipoPregunta:
        if v not in TIPOS_LLM:
            raise ValueError(f"tipo debe ser conceptual, patron o tradeoff (recibido '{v.value}')")
        return v

    @field_validator("tipo", mode="before")
    @classmethod
    def _minusculas(cls, v: object) -> object:
        # El LLM a veces devuelve "CONCEPTUAL" o "Patrón".
        return normalizar(v) if isinstance(v, str) else v


def extraer_json(texto: str) -> object:
    """json.loads tolerando bloques ```json ... ``` alrededor. Lanza ValueError si no es JSON."""
    limpio = texto.strip()
    if limpio.startswith("```"):
        limpio = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", limpio)
    return json.loads(limpio)


class Classifier:
    """Clasifica una pregunta en un TipoPregunta (reglas + LLM como respaldo)."""

    MAX_INTENTOS = 2  # el original + 1 reintento

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def clasificar(self, texto: str) -> Clasificacion:
        """Reglas primero; si ninguna aplica, el LLM."""
        return clasificar_por_reglas(texto) or self._clasificar_por_llm(texto)

    def _clasificar_por_llm(self, texto: str) -> Clasificacion:
        """LLM a temperatura 0 con salida JSON; 1 reintento; si no, CONCEPTUAL 0.3 (origen reglas)."""
        mensajes = [{"role": "user", "content": texto}]
        for intento in range(1, self.MAX_INTENTOS + 1):
            salida = self._llm.generar(SYSTEM_PROMPT_CLASIFICADOR, mensajes, temperatura=0.0, max_tokens=200)
            try:
                datos = _SalidaLLM.model_validate(extraer_json(salida))
            except (ValueError, ValidationError) as exc:  # json.JSONDecodeError hereda de ValueError
                logger.warning("Clasificador: JSON inválido (intento %d): %r -> %s", intento, salida[:200], exc)
                mensajes = [
                    *mensajes,
                    {"role": "assistant", "content": salida},
                    {"role": "user", "content": f"Eso no es un JSON válido ({exc}). Responde solo con el objeto JSON."},
                ]
                continue
            return Clasificacion(tipo=datos.tipo, confianza=datos.confianza, razon=datos.razon, origen="llm")

        return Clasificacion(
            tipo=TipoPregunta.CONCEPTUAL,
            confianza=CONFIANZA_FALLBACK,
            razon="El LLM no devolvió un JSON válido tras reintentar; se asume conceptual con baja confianza.",
            origen="reglas",
        )
