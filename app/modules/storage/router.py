"""Endpoints de sincronización del corpus (protegidos con X-API-Key == ADMIN_API_KEY)."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.deps import get_sync_service, require_admin_key
from app.modules.storage.client import StorageError
from app.modules.storage.scheduler import proxima_ejecucion
from app.modules.storage.schemas import EstadoSync, ObjetoRemoto, ResumenSync, RunAceptado
from app.modules.storage.sync import SyncService, sync_en_curso

router = APIRouter(prefix="/sync", tags=["sync"], dependencies=[Depends(require_admin_key)])


@router.post(
    "/run",
    response_model=ResumenSync,
    responses={202: {"model": RunAceptado, "description": "Con ?background=true"}},
)
def run(
    background_tasks: BackgroundTasks,
    background: bool = Query(False, description="Responde 202 y sincroniza en segundo plano"),
    service: SyncService = Depends(get_sync_service),
):
    """Sincronización manual inmediata (el mismo proceso que el cron)."""
    if not background:
        return service.sincronizar(disparado_por="manual")
    if sync_en_curso():
        aceptado = RunAceptado(estado="en_curso", mensaje="Ya hay una sincronización en curso; no se lanza otra.")
    else:
        background_tasks.add_task(service.sincronizar, disparado_por="manual")
        aceptado = RunAceptado(estado="programada", mensaje="Sincronización lanzada; consulta GET /sync/status.")
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=aceptado.model_dump())


@router.get("/status", response_model=EstadoSync)
def estado(
    request: Request,
    settings: Settings = Depends(get_settings),
    service: SyncService = Depends(get_sync_service),
) -> EstadoSync:
    """Última sincronización, si hay una en curso y la próxima ejecución del cron."""
    return EstadoSync(
        backend=settings.storage_backend,
        sync_enabled=settings.sync_enabled,
        intervalo_horas=settings.sync_interval_hours,
        en_curso=sync_en_curso(),
        proxima_ejecucion=proxima_ejecucion(getattr(request.app.state, "scheduler", None)),
        ultima=service.ultima(),
    )


@router.get("/history", response_model=list[ResumenSync])
def historial(
    limit: int = Query(10, ge=1, le=100), service: SyncService = Depends(get_sync_service)
) -> list[ResumenSync]:
    """Últimas sincronizaciones, de la más reciente a la más antigua."""
    return service.historial(limit)


@router.get("/remote", response_model=list[ObjetoRemoto])
def remoto(service: SyncService = Depends(get_sync_service)) -> list[ObjetoRemoto]:
    """Lo que hay en el bucket bajo R2_PREFIX, sin descargar nada."""
    try:
        return service.remoto()
    except StorageError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
