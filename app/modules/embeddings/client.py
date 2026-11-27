"""Clientes de embeddings intercambiables, elegidos por EMBEDDINGS_PROVIDER."""

from abc import ABC, abstractmethod

import httpx

from app.core.config import Settings


class EmbeddingsError(RuntimeError):
    """Error al obtener embeddings (conexión, respuesta inválida o dimensión incorrecta)."""


class EmbeddingsClient(ABC):
    """Interfaz común para cualquier proveedor de embeddings."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Devuelve un vector por cada texto, en el mismo orden."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensión de los vectores producidos (debe coincidir con EMBEDDINGS_DIM)."""
        raise NotImplementedError


class OllamaEmbeddingsClient(EmbeddingsClient):
    """Embeddings servidos por Ollama local (por defecto bge-m3, 1024 dimensiones)."""

    BATCH_SIZE = 16

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        """Guarda URL, modelo y dimensión. `client` permite inyectar un httpx.Client (tests)."""
        self._url = f"{base_url.rstrip('/')}/api/embed"
        self._model = model
        self._dimension = dimension
        self._client = client or httpx.Client(timeout=timeout_s)

    @property
    def dimension(self) -> int:
        """Dimensión configurada (EMBEDDINGS_DIM)."""
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        """POST {OLLAMA_URL}/api/embed en lotes de BATCH_SIZE, validando la dimensión."""
        vectores: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            vectores.extend(self._embed_lote(texts[i : i + self.BATCH_SIZE]))
        return vectores

    def _embed_lote(self, lote: list[str]) -> list[list[float]]:
        try:
            resp = self._client.post(self._url, json={"model": self._model, "input": lote})
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise EmbeddingsError(
                f"Ollama respondió {exc.response.status_code} en {self._url} "
                f"(modelo '{self._model}'): {exc.response.text[:200]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingsError(f"No se pudo conectar con Ollama en {self._url}: {exc}") from exc

        embeddings = resp.json().get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(lote):
            raise EmbeddingsError(
                f"Respuesta inválida de Ollama: se esperaban {len(lote)} embeddings, "
                f"llegaron {len(embeddings) if isinstance(embeddings, list) else 'ninguno'}"
            )
        for vector in embeddings:
            if len(vector) != self._dimension:
                raise EmbeddingsError(
                    f"El modelo '{self._model}' devolvió vectores de dimensión {len(vector)}, "
                    f"pero EMBEDDINGS_DIM={self._dimension}. Ajusta EMBEDDINGS_DIM o el modelo."
                )
        return embeddings


def create_embeddings_client(settings: Settings) -> EmbeddingsClient:
    """Instancia el cliente de embeddings según EMBEDDINGS_PROVIDER.

    Para añadir otro proveedor: implementar EmbeddingsClient y añadir una rama aquí.
    """
    if settings.embeddings_provider == "ollama":
        return OllamaEmbeddingsClient(
            base_url=settings.ollama_url,
            model=settings.embeddings_model,
            dimension=settings.embeddings_dim,
        )
    raise ValueError(f"EMBEDDINGS_PROVIDER no soportado: {settings.embeddings_provider}")
