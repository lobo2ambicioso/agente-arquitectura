"""Comprobaciones de disponibilidad de servicios externos (FUNCIONAL)."""

import asyncio

import httpx

from app.core.config import Settings


async def _responde(client: httpx.AsyncClient, url: str) -> bool:
    """True si la URL responde con un código 2xx."""
    try:
        resp = await client.get(url)
        return resp.is_success
    except httpx.HTTPError:
        return False


async def check_qdrant(client: httpx.AsyncClient, settings: Settings) -> bool:
    """Comprueba el endpoint /healthz de Qdrant."""
    return await _responde(client, f"{settings.qdrant_url.rstrip('/')}/healthz")


async def check_ollama(client: httpx.AsyncClient, settings: Settings) -> bool:
    """Comprueba el endpoint /api/version de Ollama."""
    return await _responde(client, f"{settings.ollama_url.rstrip('/')}/api/version")


async def check_services(settings: Settings) -> dict[str, bool]:
    """Comprueba Qdrant y Ollama en paralelo."""
    async with httpx.AsyncClient(timeout=settings.health_timeout_s) as client:
        qdrant, ollama = await asyncio.gather(
            check_qdrant(client, settings), check_ollama(client, settings)
        )
    return {"qdrant": qdrant, "ollama": ollama}
