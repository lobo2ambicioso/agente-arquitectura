"""Comprobaciones de disponibilidad de servicios externos (FUNCIONAL)."""

import asyncio

import httpx

from app.core.config import Settings

LLM_TIMEOUT_S = 5.0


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


def _mismo_modelo(buscado: str, disponible: str) -> bool:
    """'qwen2.5' coincide con 'qwen2.5:latest'; con etiqueta explícita debe coincidir exacta."""
    if ":" not in buscado:
        buscado = f"{buscado}:latest"
    if ":" not in disponible:
        disponible = f"{disponible}:latest"
    return buscado == disponible


async def check_llm(client: httpx.AsyncClient, settings: Settings) -> bool:
    """OpenRouter: GET {base_url}/models (no consume créditos). Ollama: LLM_MODEL_ANSWER en /api/tags."""
    try:
        if settings.llm_provider == "openrouter":
            resp = await client.get(f"{settings.openrouter_base_url.rstrip('/')}/models", timeout=LLM_TIMEOUT_S)
            return resp.is_success
        resp = await client.get(f"{settings.ollama_url.rstrip('/')}/api/tags")
        if not resp.is_success:
            return False
        modelos = resp.json().get("models") or []
        return any(_mismo_modelo(settings.llm_model_answer, m.get("name", "")) for m in modelos)
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


async def check_services(settings: Settings) -> dict[str, bool]:
    """Comprueba Qdrant, Ollama y el LLM configurado en paralelo."""
    async with httpx.AsyncClient(timeout=settings.health_timeout_s) as client:
        qdrant, ollama, llm = await asyncio.gather(
            check_qdrant(client, settings), check_ollama(client, settings), check_llm(client, settings)
        )
    return {"qdrant": qdrant, "ollama": ollama, "llm": llm}
