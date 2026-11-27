"""Punto de entrada de la API del agente de Arquitectura de Software."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.core.config import Settings, get_settings
from app.core.deps import build_sync_service
from app.core.health import check_services
from app.modules.agent.router import router as agent_router
from app.modules.chat.router import router as chat_router
from app.modules.fewshot.router import router as fewshot_router
from app.modules.llm.router import router as llm_router
from app.modules.rag.router import router as rag_router
from app.modules.storage.client import StorageNoConfigurado
from app.modules.storage.router import router as sync_router
from app.modules.storage.scheduler import crear_scheduler, proxima_ejecucion
from app.modules.tools.router import router as tools_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Arranca el cron de sincronización del corpus (solo en este servicio, no en el bot)."""
    app.state.scheduler = None
    settings = get_settings()
    if settings.sync_enabled:
        try:
            service = build_sync_service(settings)
        except StorageNoConfigurado as exc:
            logger.error("Sincronización desactivada: %s", exc)
        else:

            def ejecutar(disparado_por: str) -> None:
                try:
                    service.sincronizar(disparado_por=disparado_por)
                except Exception:  # el cron nunca debe morir por una sync fallida
                    logger.exception("Error inesperado en la sincronización (%s)", disparado_por)

            scheduler = crear_scheduler(settings, ejecutar)
            scheduler.start()
            app.state.scheduler = scheduler
            logger.info(
                "Cron de sync cada %s h (backend=%s); próxima: %s",
                settings.sync_interval_hours, settings.storage_backend, proxima_ejecucion(scheduler),
            )
    try:
        yield
    finally:
        if app.state.scheduler is not None:
            app.state.scheduler.shutdown(wait=False)


def create_app() -> FastAPI:
    """Crea la aplicación FastAPI y registra los routers de cada módulo."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Agente de IA de Arquitectura de Software (RAG + cálculo + decisión + few-shot).",
        lifespan=lifespan,
    )

    # TODO: configurar logging JSON con app.core.logging.setup_logging(settings.log_level)
    # Mientras tanto, formato de texto para que los logger.info de app.* lleguen a los logs del contenedor.
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")

    app.include_router(chat_router)
    app.include_router(rag_router)
    app.include_router(llm_router)
    app.include_router(tools_router)
    app.include_router(fewshot_router)
    app.include_router(agent_router)
    app.include_router(sync_router)

    @app.get("/health", tags=["health"])
    async def health(settings: Settings = Depends(get_settings)) -> dict[str, str | bool]:
        """Comprobación de vida del servicio y de sus dependencias (Qdrant, Ollama, LLM)."""
        return {"status": "ok", **(await check_services(settings))}

    return app


app = create_app()
