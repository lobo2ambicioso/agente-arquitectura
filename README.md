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
                     Ollama local (LLM clasificador + LLM de respuesta)
```

- **Canal**: bot de Telegram con la API oficial (`python-telegram-bot`) por long polling; no requiere webhook ni HTTPS público.
- **API HTTP** (`agente`, FastAPI): mismos servicios expuestos en `/chat`, `/rag/*`, `/tools/*` y `/health`, para ingesta, depuración y evaluación.
- **LLM**: Ollama local por defecto (`LLM_PROVIDER=ollama`, modelos `LLM_MODEL_CLASSIFIER` y `LLM_MODEL_ANSWER`). OpenRouter (SDK `openai`) queda preparado como alternativa con `LLM_PROVIDER=openrouter`.
- **Embeddings**: Ollama local con `bge-m3` (1024 dimensiones), almacenados en Qdrant con distancia coseno.

## Requisitos

## Levantar en local

```bash
cp .env.example .env            # rellena TELEGRAM_BOT_TOKEN y LLM_MODEL_CLASSIFIER / LLM_MODEL_ANSWER
docker compose up -d --build    # agente, bot, qdrant, ollama y ollama-init
docker compose logs -f ollama-init   # espera el pull de bge-m3 y de los modelos LLM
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
