"""Cálculo de disponibilidad de sistemas: serie, paralelo y redundancia k-de-n."""

from app.modules.tools.schemas import AvailabilityRequest, AvailabilityResponse


def disponibilidad_serie(disponibilidades: list[float]) -> float:
    """Devolverá el producto de las disponibilidades (todos deben funcionar)."""
    raise NotImplementedError


def disponibilidad_paralelo(disponibilidades: list[float]) -> float:
    """Devolverá 1 - producto(1 - a_i) (basta con que funcione uno)."""
    raise NotImplementedError


def disponibilidad_redundancia(a: float, n: int, k: int) -> float:
    """Devolverá la probabilidad de que al menos k de n réplicas idénticas estén disponibles."""
    raise NotImplementedError


def a_nueves(disponibilidad: float) -> float:
    """Convertirá una disponibilidad al número de nueves (-log10(1 - A))."""
    raise NotImplementedError


def downtime_anual_minutos(disponibilidad: float) -> float:
    """Devolverá los minutos de indisponibilidad esperados en un año."""
    raise NotImplementedError


class AvailabilityService:
    """Servicio que valida la petición y despacha al cálculo correspondiente."""

    def __init__(self) -> None:
        """Sin dependencias por ahora."""
        pass

    def calcular(self, req: AvailabilityRequest) -> AvailabilityResponse:
        """Validará parámetros según el modo, calculará y construirá la respuesta."""
        raise NotImplementedError

    def extraer_parametros(self, texto: str) -> AvailabilityRequest | None:
        """Intentará extraer modo y valores numéricos de una pregunta en lenguaje natural."""
        raise NotImplementedError
