"""Clientes LLM intercambiables, elegidos por la variable LLM_PROVIDER."""

from abc import ABC, abstractmethod

from app.core.config import Settings


class LLMClient(ABC):
    """Interfaz común para cualquier proveedor de LLM. Cada instancia usa un único modelo."""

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


class OpenRouterLLMClient(LLMClient):
    """Cliente OpenRouter usando el SDK `openai` (API compatible con OpenAI)."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str, model: str, base_url: str = BASE_URL) -> None:
        """Creará openai.OpenAI(api_key=..., base_url=...) y guardará el modelo."""
        pass

    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Llamará a chat.completions.create y devolverá el contenido del primer choice."""
        raise NotImplementedError


class OllamaLLMClient(LLMClient):
    """Cliente para un modelo local servido por Ollama (Ruta 1)."""

    def __init__(self, base_url: str, model: str) -> None:
        """Guardará OLLAMA_URL y el modelo y preparará un cliente httpx."""
        pass

    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Llamará a POST {OLLAMA_URL}/api/chat y devolverá el texto."""
        raise NotImplementedError


def create_llm_client(settings: Settings, model: str) -> LLMClient:
    """Instancia el cliente según LLM_PROVIDER para el modelo indicado.

    Se usa dos veces: con LLM_MODEL_CLASSIFIER y con LLM_MODEL_ANSWER.
    """
    if settings.llm_provider == "openrouter":
        api_key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
        return OpenRouterLLMClient(api_key=api_key, model=model, base_url=settings.openrouter_base_url)
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(base_url=settings.ollama_url, model=model)
    raise ValueError(f"LLM_PROVIDER no soportado: {settings.llm_provider}")
