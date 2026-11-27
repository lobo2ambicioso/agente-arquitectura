"""Cron de sincronización (APScheduler) para el servicio "agente". El bot no lo arranca: correría dos veces."""

import logging
from collections.abc import Callable
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from app.core.config import Settings

logger = logging.getLogger(__name__)

JOB_ID = "sync_r2"
JOB_STARTUP_ID = "sync_r2_startup"


def crear_scheduler(settings: Settings, ejecutar: Callable[[str], object]) -> BackgroundScheduler | None:
    """Scheduler con el job "sync_r2" cada SYNC_INTERVAL_HOURS (sin arrancar). None si SYNC_ENABLED=false.

    `ejecutar(disparado_por)` lanza una sincronización. Con SYNC_ON_STARTUP añade una ejecución única
    inmediata, en segundo plano, para no retrasar el arranque de la API.
    """
    if not settings.sync_enabled:
        logger.info("SYNC_ENABLED=false: no se programa la sincronización")
        return None

    scheduler = BackgroundScheduler(timezone=timezone.utc)
    scheduler.add_job(
        ejecutar,
        IntervalTrigger(hours=settings.sync_interval_hours),
        id=JOB_ID,
        kwargs={"disparado_por": "cron"},
        max_instances=1,  # nunca dos a la vez desde el cron (además del lock de SyncService)
        coalesce=True,  # si se acumulan ejecuciones perdidas (p. ej. tras suspender), corre una sola
        replace_existing=True,
    )
    if settings.sync_on_startup:
        scheduler.add_job(
            ejecutar,
            "date",
            run_date=datetime.now(timezone.utc),
            id=JOB_STARTUP_ID,
            kwargs={"disparado_por": "startup"},
            misfire_grace_time=None,
        )
    return scheduler


def proxima_ejecucion(scheduler: BackgroundScheduler | None) -> datetime | None:
    """Próxima ejecución del cron (no la de arranque)."""
    job = scheduler.get_job(JOB_ID) if scheduler else None
    return job.next_run_time if job else None
