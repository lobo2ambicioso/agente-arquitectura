"""Clientes LLM intercambiables, elegidos por la variable LLM_PROVIDER.

Mismo estilo que embeddings/client.py: el cliente HTTP/SDK es inyectable (tests) y
todos los fallos salen como LLMError con un mensaje en español.
"""

import logging
import re
import time
from abc import ABC, abstractmethod

import httpx
import openai
from openai import OpenAI

from app.core.config import Settings
from app.modules.llm.schemas import Generacion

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

    def generar_detallado(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> Generacion:
        """Como generar(), pero con finish_reason y tokens. Por defecto sin metadatos."""
        return Generacion(texto=self.generar(system, mensajes, temperatura, max_tokens))


# Modelos de razonamiento: gastan tokens pensando antes de escribir `content`.
# Se compara el nombre sin el prefijo del proveedor ("openai/gpt-5-nano" -> "gpt-5-nano").
_MODELO_RAZONAMIENTO = re.compile(r"^(gpt-5|o\d)([-.:]|$)", re.IGNORECASE)
REASONING_EFFORT = "low"
MAX_TOKENS_RAZONAMIENTO = 2000


def es_modelo_razonamiento(modelo: str) -> bool:
    """True para gpt-5*, o1, o3, o4-mini... (con o sin prefijo 'openai/')."""
    return bool(_MODELO_RAZONAMIENTO.match(modelo.rsplit("/", 1)[-1]))


def _log_crudo(proveedor: str, modelo: str, contenido: object, finish_reason: object, usage: object) -> None:
    """Respuesta tal cual llega del proveedor, antes de cualquier post-proceso."""
    logger.info(
        "llm %s/%s respuesta cruda: finish_reason=%s usage=%s content=%r",
        proveedor,
        modelo,
        finish_reason,
        usage,
        contenido if not isinstance(contenido, str) else contenido[:2000],
    )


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
        """Devuelve solo el texto de generar_detallado()."""
        return self.generar_detallado(system, mensajes, temperatura, max_tokens).texto

    def generar_detallado(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> Generacion:
        """chat.completions.create con [system, *mensajes].

        En modelos de razonamiento pide reasoning.effort=low y sube max_tokens a 2000 como mínimo:
        si no, el razonamiento consume todo el presupuesto y `content` llega vacío (finish_reason=length).
        """
        inicio = time.perf_counter()
        extra: dict = {}
        if es_modelo_razonamiento(self.modelo):
            extra["extra_body"] = {"reasoning": {"effort": REASONING_EFFORT}}
            max_tokens = max(max_tokens, MAX_TOKENS_RAZONAMIENTO)
        try:
            resp = self._client.chat.completions.create(
                model=self.modelo,
                messages=[{"role": "system", "content": system}, *mensajes],
                temperature=temperatura,
                max_tokens=max_tokens,
                **extra,
            )
        except openai.APIStatusError as exc:
            raise LLMError(
                f"OpenRouter respondió {exc.status_code} (modelo '{self.modelo}'): {str(exc.message)[:200]}"
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"No se pudo conectar con OpenRouter (modelo '{self.modelo}'): {exc}") from exc

        choice = resp.choices[0] if resp.choices else None
        contenido = choice.message.content if choice else None
        finish_reason = choice.finish_reason if choice else None
        uso = resp.usage
        _log_crudo(self.proveedor, self.modelo, contenido, finish_reason, uso.model_dump() if uso else None)

        tokens_in = uso.prompt_tokens if uso else None
        tokens_out = uso.completion_tokens if uso else None
        detalles = getattr(uso, "completion_tokens_details", None) if uso else None
        tokens_razon = getattr(detalles, "reasoning_tokens", None) if detalles else None

        if not contenido or not contenido.strip():
            raise LLMError(
                f"OpenRouter devolvió una respuesta vacía (modelo '{self.modelo}'), "
                f"finish_reason={finish_reason}, tokens salida={tokens_out}, razonamiento={tokens_razon}."
            )

        _log_llamada(self.proveedor, self.modelo, inicio, tokens_in, tokens_out)
        return Generacion(
            texto=contenido.strip(),
            finish_reason=finish_reason,
            tokens_entrada=tokens_in,
            tokens_salida=tokens_out,
            tokens_razonamiento=tokens_razon,
        )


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
        """Devuelve solo el texto de generar_detallado()."""
        return self.generar_detallado(system, mensajes, temperatura, max_tokens).texto

    def generar_detallado(
        self,
        system: str,
        mensajes: list[dict[str, str]],
        temperatura: float = 0.2,
        max_tokens: int = 1024,
    ) -> Generacion:
        """POST {OLLAMA_URL}/api/chat sin streaming; message.content + done_reason y tokens."""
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
        finish_reason = datos.get("done_reason")
        tokens_in, tokens_out = datos.get("prompt_eval_count"), datos.get("eval_count")
        _log_crudo(
            self.proveedor, self.modelo, contenido, finish_reason, {"prompt_tokens": tokens_in, "completion_tokens": tokens_out}
        )
        if not isinstance(contenido, str) or not contenido.strip():
            raise LLMError(
                f"Ollama devolvió una respuesta vacía (modelo '{self.modelo}'), finish_reason={finish_reason}."
            )

        _log_llamada(self.proveedor, self.modelo, inicio, tokens_in, tokens_out)
        return Generacion(
            texto=contenido.strip(), finish_reason=finish_reason, tokens_entrada=tokens_in, tokens_salida=tokens_out
        )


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
