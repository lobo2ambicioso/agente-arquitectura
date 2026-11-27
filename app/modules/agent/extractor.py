"""Extracción de la topología de disponibilidad a partir de la pregunta (LLM + validación Pydantic).

El LLM solo traduce el texto al JSON de tools/schemas.py; el cálculo lo hace la herramienta.
Si el JSON no valida, se reintenta una vez pasándole el error; si vuelve a fallar -> None.
"""

import logging

from pydantic import ValidationError

from app.modules.agent.classifier import extraer_json
from app.modules.llm.client import LLMClient
from app.modules.tools.schemas import AvailabilityRequest

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_EXTRACTOR = """Conviertes una pregunta de disponibilidad en el JSON de entrada de una calculadora.

Formato: {"topologia": <nodo>} y, solo si la pregunta da un periodo distinto de un año, "horas_periodo": <horas>.
Cada nodo tiene "tipo" y un "nombre" ÚNICO en todo el árbol:
- {"tipo": "componente", "nombre": ..., "disponibilidad": <0-1>}  o  {"tipo": "componente", "nombre": ..., "mtbf": <horas>, "mttr": <horas>}
- {"tipo": "serie", "nombre": ..., "elementos": [<nodo>, ...]}      todos deben funcionar (al menos 1 elemento)
- {"tipo": "paralelo", "nombre": ..., "elementos": [<nodo>, ...]}   basta con uno (al menos 2 elementos)
- {"tipo": "k_de_n", "nombre": ..., "k": <int>, "n": <int>, "disponibilidad": <0-1>}   n réplicas idénticas, funcionan si k funcionan

Reglas:
- Los porcentajes se escriben como fracción: 99.9% -> 0.999, 99.95% -> 0.9995.
- "N servidores en paralelo" son N componentes distintos dentro de un nodo paralelo (web1, web2, ...).
- MTBF y MTTR en horas (convierte días o minutos).
- Usa solo los datos de la pregunta; no inventes componentes, valores ni cómo se conectan.
- "Réplicas", "redundancia", "failover" o "basta con que funcione uno" implican paralelo; "detrás de", "depende de" o "y además" implican serie.
- Si falta un dato imprescindible (la disponibilidad de algún componente, o cómo se conectan cuando hay varios y la pregunta no lo dice), NO lo supongas: responde {"falta": "<qué dato falta, en una frase>"}.
- Responde SOLO con el JSON, sin texto alrededor ni bloques de código.

Ejemplo 1
Pregunta: Un balanceador de 99.99% delante de 3 servidores de aplicación en paralelo de 99.5% cada uno.
{"topologia": {"tipo": "serie", "nombre": "sistema", "elementos": [{"tipo": "componente", "nombre": "balanceador", "disponibilidad": 0.9999}, {"tipo": "paralelo", "nombre": "app", "elementos": [{"tipo": "componente", "nombre": "app1", "disponibilidad": 0.995}, {"tipo": "componente", "nombre": "app2", "disponibilidad": 0.995}, {"tipo": "componente", "nombre": "app3", "disponibilidad": 0.995}]}]}}

Ejemplo 2
Pregunta: Un clúster de 5 nodos de 99% que necesita al menos 3 nodos activos (quórum).
{"topologia": {"tipo": "k_de_n", "nombre": "cluster", "k": 3, "n": 5, "disponibilidad": 0.99}}

Ejemplo 3
Pregunta: Una base de datos con MTBF de 2000 horas y MTTR de 4 horas, en serie con una cola de 99.9%.
{"topologia": {"tipo": "serie", "nombre": "sistema", "elementos": [{"tipo": "componente", "nombre": "bd", "mtbf": 2000, "mttr": 4}, {"tipo": "componente", "nombre": "cola", "disponibilidad": 0.999}]}}"""


class TopologyExtractor:
    """Pregunta en lenguaje natural -> AvailabilityRequest validado (o None)."""

    MAX_INTENTOS = 2  # el original + 1 reintento con el error

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def extraer_topologia(self, texto: str) -> AvailabilityRequest | None:
        """None si tras reintentar el LLM no produce una topología válida (luego se pedirá aclarar)."""
        mensajes = [{"role": "user", "content": f"Pregunta: {texto}"}]
        for intento in range(1, self.MAX_INTENTOS + 1):
            salida = self._llm.generar(SYSTEM_PROMPT_EXTRACTOR, mensajes, temperatura=0.0, max_tokens=800)
            try:
                datos = extraer_json(salida)
                if isinstance(datos, dict) and "falta" in datos:
                    # El LLM reconoce que falta información: reintentar solo le empujaría a inventarla.
                    logger.info("Extractor: falta información -> %s", datos["falta"])
                    return None
                return AvailabilityRequest.model_validate(datos)
            except (ValueError, ValidationError) as exc:
                logger.warning("Extractor: topología inválida (intento %d): %r -> %s", intento, salida[:300], exc)
                mensajes = [
                    *mensajes,
                    {"role": "assistant", "content": salida},
                    {
                        "role": "user",
                        "content": f"El JSON no es válido:\n{exc}\nCorrígelo y responde solo con el JSON.",
                    },
                ]
        return None
