"""DTOs del banco few-shot (validados con Pydantic al cargar el YAML)."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.modules.agent.schemas import Clasificacion, Decision, TipoPregunta
from app.modules.llm.schemas import Fuente

# DIRECTO no redacta con LLM, así que no tiene banco.
TIPOS_BANCO = (TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF, TipoPregunta.CALCULO)


class EjemploFewShot(BaseModel):
    """Un ejemplo del banco: pregunta y la respuesta que querríamos obtener."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    tipo: TipoPregunta
    pregunta: str = Field(..., min_length=1)
    respuesta_ideal: str = Field(..., min_length=1)
    fuentes: list[str] = Field(default_factory=list)
    notas: str = ""

    @model_validator(mode="after")
    def _tipo_con_banco(self) -> "EjemploFewShot":
        if self.tipo not in TIPOS_BANCO:
            raise ValueError(f"'{self.id}': el tipo '{self.tipo.value}' no tiene banco few-shot")
        return self


class ArchivoBanco(BaseModel):
    """Contenido de un fichero bank/<tipo>.yaml."""

    model_config = ConfigDict(extra="forbid")

    tipo: TipoPregunta
    ejemplos: list[EjemploFewShot] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _mismo_tipo(self) -> "ArchivoBanco":
        distintos = [e.id for e in self.ejemplos if e.tipo != self.tipo]
        if distintos:
            raise ValueError(f"ejemplos con tipo distinto al del fichero ('{self.tipo.value}'): {', '.join(distintos)}")
        return self


class SeleccionFewShot(BaseModel):
    """Ejemplos elegidos para una pregunta, del más al menos parecido."""

    ejemplos: list[EjemploFewShot] = Field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [e.id for e in self.ejemplos]


class IndexFewShotResponse(BaseModel):
    """Resumen de POST /fewshot/index."""

    coleccion: str
    ejemplos: int
    por_tipo: dict[str, int]


class CompareRequest(BaseModel):
    """Petición de POST /fewshot/compare."""

    pregunta: str = Field(..., min_length=1)


class Variante(BaseModel):
    """Una de las dos respuestas de la comparación."""

    respuesta: str
    fuentes: list[Fuente] = Field(default_factory=list)
    fewshot_ids: list[str] = Field(default_factory=list)
    latencia_ms: int


class CompareResponse(BaseModel):
    """La misma pregunta, con la misma clasificación, fragmentos y decisión, redactada sin y con few-shot."""

    pregunta: str
    clasificacion: Clasificacion
    decision: Decision
    sin_fewshot: Variante
    con_fewshot: Variante
