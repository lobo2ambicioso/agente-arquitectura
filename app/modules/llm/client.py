"""Clientes LLM intercambiables, elegidos por la variable LLM_PROVIDER.

Mismo estilo que embeddings/client.py: el cliente HTTP/SDK es inyectable (tests) y
todos los fallos salen como LLMError con un mensaje en español.
"""

import logging
import time
from abc import ABC, abstractmethod

import httpx
import openai
from openai import OpenAI

from app.core.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Error al generar con el LLM (conexión, HTTP, modelo no disponible o respuesta vacía)."""


class LLMClient(ABC):
    """Interfaz común para cualquier proveedor de LLM. Cada instancia usa un único modelo."""

    proveedor: str = ""
    modelo: str = ""

    @abstractmethod
    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Genera una respuesta de texto a partir del prompt de sistema y los mensajes."""
        raise NotImplementedError


def _log_llamada(proveedor: str, modelo: str, inicio: float, tokens_in: int | None, tokens_out: int | None) -> None:
    latencia_ms = round((time.perf_counter() - inicio) * 1000)
    logger.info(
        "llm %s/%s %d ms (tokens entrada=%s salida=%s)",
        proveedor,
        modelo,
        latencia_ms,
        tokens_in,
        tokens_out,
        extra={
            "proveedor": proveedor,
            "modelo": modelo,
            "latencia_ms": latencia_ms,
            "tokens_entrada": tokens_in,
            "tokens_salida": tokens_out,
        },
    )


class OpenRouterLLMClient(LLMClient):
    """Cliente OpenRouter usando el SDK `openai` (API compatible con OpenAI)."""

    BASE_URL = "https://openrouter.ai/api/v1"
    TIMEOUT_S = 60.0
    MAX_RETRIES = 2

    proveedor = "openrouter"

    def __init__(self, api_key: str, model: str, base_url: str = BASE_URL, client: OpenAI | None = None) -> None:
        """`client` permite inyectar un OpenAI ya construido (tests)."""
        self.modelo = model
        self._client = client or OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.TIMEOUT_S,
            max_retries=self.MAX_RETRIES,
            default_headers={"X-Title": "agente-arquitectura"},
        )

    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """chat.completions.create con [system, *mensajes]; devuelve el contenido del primer choice."""
        inicio = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(
                model=self.modelo,
                messages=[{"role": "system", "content": system}, *mensajes],
                temperature=temperatura,
                max_tokens=max_tokens,
            )
        except openai.APIStatusError as exc:
            raise LLMError(
                f"OpenRouter respondió {exc.status_code} (modelo '{self.modelo}'): {str(exc.message)[:200]}"
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"No se pudo conectar con OpenRouter (modelo '{self.modelo}'): {exc}") from exc

        contenido = resp.choices[0].message.content if resp.choices else None
        if not contenido or not contenido.strip():
            raise LLMError(f"OpenRouter devolvió una respuesta vacía (modelo '{self.modelo}').")

        uso = resp.usage
        _log_llamada(
            self.proveedor,
            self.modelo,
            inicio,
            uso.prompt_tokens if uso else None,
            uso.completion_tokens if uso else None,
        )
        return contenido.strip()


class OllamaLLMClient(LLMClient):
    """Cliente para un modelo local servido por Ollama."""

    TIMEOUT_S = 120.0

    proveedor = "ollama"

    def __init__(self, base_url: str, model: str, http: httpx.Client | None = None) -> None:
        """`http` permite inyectar un httpx.Client (tests)."""
        self.modelo = model
        self._url = f"{base_url.rstrip('/')}/api/chat"
        self._http = http or httpx.Client(timeout=self.TIMEOUT_S)

    def generar(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """POST {OLLAMA_URL}/api/chat sin streaming; devuelve message.content."""
        inicio = time.perf_counter()
        payload = {
            "model": self.modelo,
            "messages": [{"role": "system", "content": system}, *mensajes],
            "stream": False,
            "options": {"temperature": temperatura, "num_predict": max_tokens},
        }
        try:
            resp = self._http.post(self._url, json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise LLMError(
                    f"El modelo '{self.modelo}' no está descargado en Ollama: ejecuta ollama pull {self.modelo}"
                ) from exc
            raise LLMError(
                f"Ollama respondió {exc.response.status_code} en {self._url} "
                f"(modelo '{self.modelo}'): {exc.response.text[:200]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"No se pudo conectar con Ollama en {self._url}: {exc}") from exc

        try:
            datos = resp.json()
        except ValueError as exc:
            raise LLMError(f"Ollama devolvió una respuesta no JSON (modelo '{self.modelo}').") from exc
        contenido = (datos.get("message") or {}).get("content")
        if not isinstance(contenido, str) or not contenido.strip():
            raise LLMError(f"Ollama devolvió una respuesta vacía (modelo '{self.modelo}').")

        _log_llamada(self.proveedor, self.modelo, inicio, datos.get("prompt_eval_count"), datos.get("eval_count"))
        return contenido.strip()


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
