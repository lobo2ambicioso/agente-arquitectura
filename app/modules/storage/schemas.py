"""DTOs del módulo storage."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Disparador = Literal["cron", "manual", "startup"]


class ObjetoRemoto(BaseModel):
    """Objeto del bucket bajo R2_PREFIX. `nombre` es la clave sin el prefijo (p. ej. "articulo_1.pdf")."""

    nombre: str
    tamano: int
    etag: str
    modificado: datetime


class ResumenSync(BaseModel):
    """Resultado de una sincronización. Los contadores son número de archivos; `archivos` da los nombres."""

    estado: Literal["ok", "con_errores", "en_curso", "error"]
    disparado_por: Disparador
    inicio: datetime
    fin: datetime | None = None
    duracion_s: float = 0.0
    nuevos: int = 0
    actualizados: int = 0
    eliminados: int = 0
    sin_cambios: int = 0
    ignorados: int = 0
    errores: list[str] = Field(default_factory=list)
    archivos: dict[str, list[str]] = Field(default_factory=dict, description="nombres por categoría")


class EstadoSync(BaseModel):
    """GET /sync/status."""

    backend: str
    sync_enabled: bool
    intervalo_horas: float
    en_curso: bool
    proxima_ejecucion: datetime | None = None
    ultima: ResumenSync | None = None


class RunAceptado(BaseModel):
    """POST /sync/run?background=true."""

    estado: Literal["programada", "en_curso"]
    mensaje: str
