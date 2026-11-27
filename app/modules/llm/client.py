"""Clientes LLM intercambiables, elegidos por la variable LLM_PROVIDER."""

from abc import ABC, abstractmethod

from app.core.config import Settings


class LLMClient(ABC):
    """Interfaz común para cualquier proveedor de LLM."""

    @abstractmethod
    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generará una respuesta de texto a partir del prompt de sistema y los mensajes."""
        raise NotImplementedError


class ApiLLMClient(LLMClient):
    """Cliente para un proveedor vía API compatible con OpenAI (Ruta 2)."""

    def __init__(self, settings: Settings) -> None:
        """Inicializará el SDK con LLM_API_KEY y LLM_MODEL."""
        pass

    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Llamará a la API de chat completions y devolverá el texto."""
        raise NotImplementedError


class OllamaLLMClient(LLMClient):
    """Cliente para un modelo local servido por Ollama (Ruta 1)."""

    def __init__(self, settings: Settings) -> None:
        """Guardará OLLAMA_URL y LLM_MODEL y preparará un cliente httpx."""
        pass

    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Llamará a /api/chat de Ollama y devolverá el texto."""
        raise NotImplementedError


def create_llm_client(settings: Settings) -> LLMClient:
    """Devolverá ApiLLMClient u OllamaLLMClient según settings.llm_provider."""
    raise NotImplementedError
