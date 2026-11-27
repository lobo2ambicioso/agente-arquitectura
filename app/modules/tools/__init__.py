"""Paquete tools: herramientas deterministas que el agente puede invocar.

TOOLS es el registro que usará el agente: nombre -> función, schema de entrada y descripción.
"""

from typing import Any

from app.modules.tools.availability import calcular_disponibilidad
from app.modules.tools.schemas import AvailabilityRequest

TOOLS: dict[str, dict[str, Any]] = {
    "disponibilidad": {
        "funcion": calcular_disponibilidad,
        "schema": AvailabilityRequest,
        "descripcion": (
            "Calcula la disponibilidad compuesta de una topología de sistema descrita como árbol "
            "(componentes, serie, paralelo con redundancia activa y k de n réplicas idénticas; "
            "admite disponibilidad directa o MTBF/MTTR en horas). Devuelve disponibilidad, "
            "porcentaje, nueves, downtime anual/mensual, desglose por nodo, puntos únicos de falla "
            "y advertencias."
        ),
    },
}
