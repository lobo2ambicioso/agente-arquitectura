"""Punto de entrada de la API del agente de Arquitectura de Software."""

import logging

from fastapi import Depends, FastAPI

from app.core.config import Settings, get_settings
from app.core.health import check_services
from app.modules.agent.router import router as agent_router
from app.modules.chat.router import router as chat_router
from app.modules.llm.router import router as llm_router
from app.modules.rag.router import router as rag_router
from app.modules.tools.router import router as tools_router


def create_app() -> FastAPI:
    """Crea la aplicación FastAPI y registra los routers de cada módulo."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Agente de IA de Arquitectura de Software (RAG + cálculo + decisión + few-shot).",
    )

    # TODO: configurar logging JSON con app.core.logging.setup_logging(settings.log_level)
    # Mientras tanto, formato de texto para que los logger.info de app.* lleguen a los logs del contenedor.
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")

    app.include_router(chat_router)
    app.include_router(rag_router)
    app.include_router(llm_router)
    app.include_router(tools_router)
    app.include_router(agent_router)

    @app.get("/health", tags=["health"])
    async def health(settings: Settings = Depends(get_settings)) -> dict[str, str | bool]:
        """Comprobación de vida del servicio y de sus dependencias (Qdrant, Ollama, LLM)."""
        return {"status": "ok", **(await check_services(settings))}

    return app


app = create_app()
