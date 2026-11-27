"""DTOs de la herramienta de cálculo de disponibilidad."""

from enum import Enum

from pydantic import BaseModel, Field


class ModoDisponibilidad(str, Enum):
    """Topología de composición de componentes."""

    SERIE = "serie"
    PARALELO = "paralelo"
    REDUNDANCIA = "redundancia"  # k-de-n con componentes idénticos


class AvailabilityRequest(BaseModel):
    """Parámetros del cálculo de disponibilidad."""

    modo: ModoDisponibilidad
    disponibilidades: list[float] = Field(
        ..., min_length=1, description="Disponibilidad de cada componente en [0, 1]"
    )
    n: int | None = Field(None, ge=1, description="Número total de réplicas (modo redundancia)")
    k: int | None = Field(None, ge=1, description="Réplicas mínimas operativas (modo redundancia)")


class AvailabilityResponse(BaseModel):
    """Resultado del cálculo."""

    modo: ModoDisponibilidad
    disponibilidad: float = Field(..., description="Disponibilidad compuesta en [0, 1]")
    nueves: float = Field(..., description="Número de nueves equivalente")
    downtime_anual_min: float = Field(..., description="Minutos de caída esperados por año")
    explicacion: str = ""
