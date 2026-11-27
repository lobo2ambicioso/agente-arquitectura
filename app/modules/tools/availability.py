"""Cálculo de disponibilidad compuesta: serie, paralelo, k-de-n y MTBF/MTTR.

Las funciones de fórmula son puras y validan su entrada (ValueError en español).
calcular_disponibilidad() recorre el árbol de AvailabilityRequest.
"""

import math
from collections.abc import Sequence

from app.modules.tools.schemas import (
    AvailabilityRequest,
    AvailabilityResponse,
    Componente,
    KDeN,
    Nodo,
    NodoCalculado,
    Paralelo,
    Serie,
)

DECIMALES = 6


# ---------------------------------------------------------------- fórmulas puras


def _comprobar(a: float) -> None:
    if not math.isfinite(a) or not 0 < a <= 1:
        raise ValueError(f"La disponibilidad debe ser un número finito en (0, 1]; recibido {a}.")


def disponibilidad_serie(disponibilidades: Sequence[float]) -> float:
    """A = Π Ai (todos deben funcionar)."""
    if not disponibilidades:
        raise ValueError("Una serie necesita al menos 1 elemento.")
    for a in disponibilidades:
        _comprobar(a)
    return math.prod(disponibilidades)


def disponibilidad_paralelo(disponibilidades: Sequence[float]) -> float:
    """A = 1 − Π(1 − Ai) (basta con que funcione uno)."""
    if len(disponibilidades) < 2:
        raise ValueError("Un paralelo necesita al menos 2 elementos.")
    for a in disponibilidades:
        _comprobar(a)
    return 1 - math.prod(1 - a for a in disponibilidades)


def disponibilidad_k_de_n(k: int, n: int, a: float) -> float:
    """A = Σ_{i=k..n} C(n,i)·a^i·(1−a)^(n−i) (al menos k de n réplicas idénticas)."""
    if k < 1 or k > n:
        raise ValueError(f"Se requiere 1 <= k <= n; recibido k={k}, n={n}.")
    _comprobar(a)
    return math.fsum(math.comb(n, i) * a**i * (1 - a) ** (n - i) for i in range(k, n + 1))


def disponibilidad_mtbf_mttr(mtbf: float, mttr: float) -> float:
    """A = MTBF / (MTBF + MTTR), ambos en horas y > 0."""
    if not (math.isfinite(mtbf) and math.isfinite(mttr)) or mtbf <= 0 or mttr <= 0:
        raise ValueError(f"MTBF y MTTR deben ser números finitos mayores que 0; recibido mtbf={mtbf}, mttr={mttr}.")
    return mtbf / (mtbf + mttr)


def a_nueves(a: float) -> float:
    """−log10(1 − A); math.inf si A == 1."""
    return math.inf if a >= 1 else -math.log10(1 - a)


def formatear_porcentaje(a: float) -> str:
    """Porcentaje con tantos decimales como nueves (mín. 2), sin ceros sobrantes: "99.95%"."""
    nueves = a_nueves(a)
    decimales = 2 if math.isinf(nueves) else min(max(2, math.ceil(nueves)), 10)
    texto = f"{a * 100:.{decimales}f}"
    entero, _, frac = texto.partition(".")
    frac = frac.rstrip("0").ljust(2, "0")
    return f"{entero}.{frac}%"


# ---------------------------------------------------------------- recorrido del árbol


def _calcular(nodo: Nodo, desglose: list[NodoCalculado], advertencias: list[str]) -> float:
    """Calcula el nodo recursivamente y añade cada resultado al desglose (hojas primero)."""
    if isinstance(nodo, Componente):
        if nodo.disponibilidad is not None:
            a = nodo.disponibilidad
        else:
            a = disponibilidad_mtbf_mttr(nodo.mtbf, nodo.mttr)
        if a == 1.0:
            advertencias.append(
                f"El componente '{nodo.nombre}' tiene disponibilidad 1.0: se asume que nunca falla."
            )
    elif isinstance(nodo, KDeN):
        a = disponibilidad_k_de_n(nodo.k, nodo.n, nodo.disponibilidad)
        if nodo.disponibilidad == 1.0:
            advertencias.append(
                f"Las réplicas de '{nodo.nombre}' tienen disponibilidad 1.0: se asume que nunca fallan."
            )
        if nodo.k == nodo.n:
            advertencias.append(
                f"'{nodo.nombre}' es {nodo.k} de {nodo.n}: con k == n no hay redundancia (equivale a una serie)."
            )
    elif isinstance(nodo, Serie):
        a = disponibilidad_serie([_calcular(h, desglose, advertencias) for h in nodo.elementos])
    elif isinstance(nodo, Paralelo):
        a = disponibilidad_paralelo([_calcular(h, desglose, advertencias) for h in nodo.elementos])
    else:  # pragma: no cover - la unión discriminada no admite otros tipos
        raise TypeError(f"Tipo de nodo no soportado: {type(nodo).__name__}")

    desglose.append(NodoCalculado(nombre=nodo.nombre, tipo=nodo.tipo, disponibilidad=round(a, DECIMALES)))
    return a


def puntos_unicos_falla(nodo: Nodo) -> list[str]:
    """Componentes alcanzables desde la raíz pasando solo por series (sin paralelo ni k_de_n por encima)."""
    if isinstance(nodo, Componente):
        return [nodo.nombre]
    if isinstance(nodo, Serie):
        return [nombre for hijo in nodo.elementos for nombre in puntos_unicos_falla(hijo)]
    return []


def calcular_disponibilidad(req: AvailabilityRequest) -> AvailabilityResponse:
    """Calcula la disponibilidad compuesta de la topología y las métricas derivadas."""
    desglose: list[NodoCalculado] = []
    advertencias: list[str] = []
    a = _calcular(req.topologia, desglose, advertencias)

    nueves = a_nueves(a)
    if math.isinf(nueves):
        advertencias.append("La disponibilidad total es 1.0: el sistema nunca falla según el modelo (nueves = infinito).")
    indisponibilidad = max(0.0, 1 - a)

    return AvailabilityResponse(
        disponibilidad=round(a, DECIMALES),
        porcentaje=formatear_porcentaje(a),
        nueves="infinito" if math.isinf(nueves) else round(nueves, 4),
        downtime_anual_horas=round(indisponibilidad * req.horas_periodo, 4),
        downtime_mensual_minutos=round(indisponibilidad * req.horas_periodo / 12 * 60, 4),
        desglose=desglose,
        puntos_unicos_falla=puntos_unicos_falla(req.topologia),
        advertencias=advertencias,
    )


class AvailabilityService:
    """Servicio inyectable (deps.get_availability_service) que envuelve el cálculo."""

    def __init__(self) -> None:
        """Sin dependencias."""
        pass

    def calcular(self, req: AvailabilityRequest) -> AvailabilityResponse:
        """Calcula la disponibilidad compuesta de la topología."""
        return calcular_disponibilidad(req)

    def extraer_parametros(self, texto: str) -> AvailabilityRequest | None:
        """Intentará construir una topología a partir de una pregunta en lenguaje natural (lo hará el agente)."""
        raise NotImplementedError
