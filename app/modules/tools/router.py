"""Controller de herramientas de cálculo."""

from fastapi import APIRouter, Depends

from app.core.deps import get_availability_service
from app.modules.tools.availability import AvailabilityService
from app.modules.tools.schemas import AvailabilityRequest, AvailabilityResponse

router = APIRouter(prefix="/tools", tags=["tools"])


@router.post("/availability", response_model=AvailabilityResponse)
def availability(
    req: AvailabilityRequest,
    service: AvailabilityService = Depends(get_availability_service),
) -> AvailabilityResponse:
    """Calcula la disponibilidad compuesta."""
    return service.calcular(req)
