"""DTOs de la herramienta de disponibilidad compuesta.

La topología es un árbol recursivo de nodos discriminados por "tipo":
componente | serie | paralelo | k_de_n.

Los errores de validación se lanzan como PydanticCustomError para que FastAPI
devuelva 422 con el mensaje en español tal cual (sin el prefijo "Value error,").
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

MAX_PROFUNDIDAD = 10
MAX_COMPONENTES = 100

TipoNodo = Literal["componente", "serie", "paralelo", "k_de_n"]


def _error(codigo: str, mensaje: str) -> PydanticCustomError:
    return PydanticCustomError(codigo, mensaje)


def validar_disponibilidad(valor: float, nombre: str) -> float:
    """Exige un número finito en (0, 1]."""
    if not math.isfinite(valor):
        raise _error("disponibilidad_no_finita", f"'{nombre}': la disponibilidad debe ser un número finito (recibido {valor}).")
    if not 0 < valor <= 1:
        raise _error(
            "disponibilidad_fuera_de_rango",
            f"'{nombre}': la disponibilidad debe estar en el intervalo (0, 1]; recibido {valor}.",
        )
    return valor


def _validar_positivo(valor: float, campo: str, nombre: str) -> float:
    if not math.isfinite(valor) or valor <= 0:
        raise _error("valor_no_positivo", f"'{nombre}': {campo} debe ser un número finito mayor que 0 (recibido {valor}).")
    return valor


class _NodoBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nombre: str = Field(..., min_length=1, description="Identificador único dentro del árbol")


class Componente(_NodoBase):
    """Componente simple. Exactamente una forma: `disponibilidad` o (`mtbf` y `mttr`) en horas."""

    tipo: Literal["componente"]
    disponibilidad: float | None = Field(None, description="Disponibilidad en (0, 1]")
    mtbf: float | None = Field(None, description="Tiempo medio entre fallos (horas)")
    mttr: float | None = Field(None, description="Tiempo medio de reparación (horas)")

    @model_validator(mode="after")
    def _una_sola_forma(self) -> Componente:
        tiene_a = self.disponibilidad is not None
        tiene_mtbf, tiene_mttr = self.mtbf is not None, self.mttr is not None
        if tiene_a and (tiene_mtbf or tiene_mttr):
            raise _error(
                "formas_mezcladas",
                f"'{self.nombre}': indica 'disponibilidad' o 'mtbf'+'mttr', no ambas formas a la vez.",
            )
        if not tiene_a and not (tiene_mtbf and tiene_mttr):
            raise _error(
                "forma_incompleta",
                f"'{self.nombre}': falta 'disponibilidad' o el par 'mtbf' y 'mttr' (ambos).",
            )
        if tiene_a:
            validar_disponibilidad(self.disponibilidad, self.nombre)
        else:
            _validar_positivo(self.mtbf, "mtbf", self.nombre)
            _validar_positivo(self.mttr, "mttr", self.nombre)
        return self


class Serie(_NodoBase):
    """Todos los elementos deben funcionar."""

    tipo: Literal["serie"]
    elementos: list[Nodo]

    @field_validator("elementos")
    @classmethod
    def _no_vacia(cls, v: list[Nodo]) -> list[Nodo]:
        if len(v) < 1:
            raise _error("serie_vacia", "Una serie necesita al menos 1 elemento.")
        return v


class Paralelo(_NodoBase):
    """Redundancia activa: basta con que funcione uno de los elementos."""

    tipo: Literal["paralelo"]
    elementos: list[Nodo]

    @field_validator("elementos")
    @classmethod
    def _min_dos(cls, v: list[Nodo]) -> list[Nodo]:
        if len(v) < 2:
            raise _error("paralelo_insuficiente", f"Un paralelo necesita al menos 2 elementos (recibidos {len(v)}).")
        return v


class KDeN(_NodoBase):
    """n réplicas idénticas; el sistema funciona si al menos k funcionan."""

    tipo: Literal["k_de_n"]
    k: int = Field(..., description="Réplicas mínimas que deben funcionar")
    n: int = Field(..., description="Réplicas totales")
    disponibilidad: float = Field(..., description="Disponibilidad de cada réplica, en (0, 1]")

    @model_validator(mode="after")
    def _k_n_validos(self) -> KDeN:
        if self.k < 1:
            raise _error("k_invalido", f"'{self.nombre}': k debe ser al menos 1 (recibido {self.k}).")
        if self.k > self.n:
            raise _error("k_mayor_que_n", f"'{self.nombre}': k ({self.k}) no puede ser mayor que n ({self.n}).")
        validar_disponibilidad(self.disponibilidad, self.nombre)
        return self


Nodo = Annotated[Union[Componente, Serie, Paralelo, KDeN], Field(discriminator="tipo")]

Serie.model_rebuild()
Paralelo.model_rebuild()


def _recorrer(nodo: Nodo, profundidad: int = 1):
    """Genera (nodo, profundidad) en preorden."""
    yield nodo, profundidad
    if isinstance(nodo, (Serie, Paralelo)):
        for hijo in nodo.elementos:
            yield from _recorrer(hijo, profundidad + 1)


class AvailabilityRequest(BaseModel):
    """Petición: topología en árbol y horas del periodo de referencia (por defecto un año)."""

    model_config = ConfigDict(extra="forbid")

    topologia: Nodo
    horas_periodo: float = Field(8760, description="Horas del periodo anual de referencia")

    @field_validator("horas_periodo")
    @classmethod
    def _horas_positivas(cls, v: float) -> float:
        return _validar_positivo(v, "horas_periodo", "horas_periodo")

    @model_validator(mode="after")
    def _limites_arbol(self) -> AvailabilityRequest:
        nodos = list(_recorrer(self.topologia))

        profundidad = max(p for _, p in nodos)
        if profundidad > MAX_PROFUNDIDAD:
            raise _error(
                "arbol_profundo",
                f"La topología tiene profundidad {profundidad}; el máximo es {MAX_PROFUNDIDAD}.",
            )

        componentes = sum(n.n if isinstance(n, KDeN) else 1 for n, _ in nodos if isinstance(n, (Componente, KDeN)))
        if componentes > MAX_COMPONENTES:
            raise _error(
                "demasiados_componentes",
                f"La topología tiene {componentes} componentes (las réplicas k_de_n cuentan por n); "
                f"el máximo es {MAX_COMPONENTES}.",
            )

        duplicados = sorted(nombre for nombre, c in Counter(n.nombre for n, _ in nodos).items() if c > 1)
        if duplicados:
            raise _error("nombres_duplicados", f"Nombres duplicados en la topología: {', '.join(duplicados)}.")
        return self


class NodoCalculado(BaseModel):
    """Paso del cálculo: disponibilidad resultante de un nodo."""

    nombre: str
    tipo: TipoNodo
    disponibilidad: float


class AvailabilityResponse(BaseModel):
    """Resultado del cálculo."""

    disponibilidad: float = Field(..., description="Disponibilidad compuesta (6 decimales)")
    porcentaje: str = Field(..., description='Disponibilidad en porcentaje, p. ej. "99.95%"')
    nueves: float | Literal["infinito"] = Field(..., description="-log10(1 - A); 'infinito' si A == 1")
    downtime_anual_horas: float
    downtime_mensual_minutos: float
    desglose: list[NodoCalculado] = Field(..., description="Disponibilidad de cada nodo, de las hojas a la raíz")
    puntos_unicos_falla: list[str] = Field(..., description="Componentes en serie sin redundancia")
    advertencias: list[str]
