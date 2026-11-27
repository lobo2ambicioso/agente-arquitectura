"""Controller de herramientas de cálculo."""

import math
from collections.abc import Callable, Coroutine
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from app.core.deps import get_availability_service
from app.modules.tools.availability import AvailabilityService
from app.modules.tools.schemas import AvailabilityRequest, AvailabilityResponse


def _sanear(valor: Any) -> Any:
    """Convierte NaN/±Infinity en texto: el JSON estándar no puede representarlos."""
    if isinstance(valor, float) and not math.isfinite(valor):
        return str(valor)
    if isinstance(valor, dict):
        return {k: _sanear(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_sanear(v) for v in valor]
    return valor


class RutaValidacionSegura(APIRoute):
    """Devuelve 422 aunque la entrada inválida contenga NaN/Infinity.

    Sin esto, el 422 por defecto incluye el valor recibido ("input": NaN) y al serializarlo
    a JSON se produce un 500.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError as exc:
                return JSONResponse(status_code=422, content={"detail": _sanear(jsonable_encoder(exc.errors()))})

        return handler


router = APIRouter(prefix="/tools", tags=["tools"], route_class=RutaValidacionSegura)

EJEMPLOS = {
    "serie_3_servicios": {
        "summary": "3 servicios en serie",
        "description": "API, servicio de pagos y servicio de notificaciones: todos deben funcionar.",
        "value": {
            "topologia": {
                "tipo": "serie",
                "nombre": "sistema",
                "elementos": [
                    {"tipo": "componente", "nombre": "api", "disponibilidad": 0.999},
                    {"tipo": "componente", "nombre": "pagos", "disponibilidad": 0.9995},
                    {"tipo": "componente", "nombre": "notificaciones", "disponibilidad": 0.998},
                ],
            }
        },
    },
    "arbol_mixto": {
        "summary": "Balanceador + 2 réplicas en paralelo + BD",
        "description": "Serie de LB, un paralelo de dos instancias de la app y la base de datos.",
        "value": {
            "topologia": {
                "tipo": "serie",
                "nombre": "sistema",
                "elementos": [
                    {"tipo": "componente", "nombre": "lb", "disponibilidad": 0.9999},
                    {
                        "tipo": "paralelo",
                        "nombre": "apps",
                        "elementos": [
                            {"tipo": "componente", "nombre": "app-1", "disponibilidad": 0.99},
                            {"tipo": "componente", "nombre": "app-2", "disponibilidad": 0.99},
                        ],
                    },
                    {"tipo": "componente", "nombre": "bd", "disponibilidad": 0.999},
                ],
            },
            "horas_periodo": 8760,
        },
    },
    "k_de_n_2_de_3": {
        "summary": "Clúster 2 de 3 (quórum)",
        "description": "3 nodos idénticos con disponibilidad 0.9; el clúster funciona con al menos 2.",
        "value": {"topologia": {"tipo": "k_de_n", "nombre": "cluster", "k": 2, "n": 3, "disponibilidad": 0.9}},
    },
}


@router.post("/availability", response_model=AvailabilityResponse)
def availability(
    req: Annotated[AvailabilityRequest, Body(openapi_examples=EJEMPLOS)],
    service: AvailabilityService = Depends(get_availability_service),
) -> AvailabilityResponse:
    """Calcula la disponibilidad compuesta de una topología (serie, paralelo, k de n, MTBF/MTTR)."""
    return service.calcular(req)
