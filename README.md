# agente-arquitectura

## Descripción

## Arquitectura

```
Telegram ──(long polling)──▶ bot (python -m app.bot_main)
                               │  en proceso, sin HTTP
                               ▼
                           ChatService ──▶ agent (clasificar → decidir)
                               │                 │
                               │        ┌────────┴────────┐
                               │        ▼                 ▼
                               │       rag              tools
                               │   (Qdrant + embeddings  (disponibilidad)
                               │    bge-m3 en Ollama)
                               ▼
                        OpenRouter (LLM clasificador + LLM de respuesta)
```

- **Canal**: bot de Telegram con la API oficial (`python-telegram-bot`) por long polling; no requiere webhook ni HTTPS público.
- **API HTTP** (`agente`, FastAPI): mismos servicios expuestos en `/chat`, `/rag/*`, `/tools/*` y `/health`, para ingesta, depuración y evaluación.
- **LLM**: OpenRouter mediante el SDK `openai` (`LLM_MODEL_CLASSIFIER` y `LLM_MODEL_ANSWER`). Ollama como alternativa local (Ruta 1).
- **Embeddings**: Ollama local con `bge-m3` (1024 dimensiones), almacenados en Qdrant con distancia coseno.

## Requisitos

## Levantar en local

```bash
cp .env.example .env            # rellena TELEGRAM_BOT_TOKEN, OPENROUTER_API_KEY y modelos
docker compose up -d --build    # agente, bot, qdrant, ollama y ollama-init
docker compose logs -f ollama-init   # espera a que termine el pull de bge-m3
                                     # (manual: docker compose exec ollama ollama pull bge-m3)
curl http://localhost:8000/health    # {"status":"ok","qdrant":true,"ollama":true}

# Ingesta del corpus (documentos en ./corpus)
curl -X POST http://localhost:8000/rag/ingest \
     -H "Content-Type: application/json" -d '{"recrear_coleccion": true}'
```

Después escribe `/start` al bot en Telegram.

## Despliegue VPS

## Corpus

## Separación entrenamiento/evaluación

## Evaluación hit@k

## Comparación

## Trazas

## ADRs
