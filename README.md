# agente-arquitectura

Agente de IA que responde preguntas de **Arquitectura de Software** por Telegram:

- **Conceptos, patrones y trade-offs** → RAG sobre un corpus propio (artículos y ADRs), siempre con citas `[documento, página]`.
- **Cálculos de disponibilidad** → una herramienta determinista (serie, paralelo, k de n, MTBF/MTTR); el LLM solo explica el resultado, nunca inventa cifras.
- **Saludos, preguntas ambiguas o fuera del corpus** → respuestas fijas, sin LLM.

La decisión entre estas rutas es lógica escrita a mano (reglas R1–R5), sin agentes prefabricados, y cada respuesta deja una traza auditable.

## Arquitectura

```
Telegram ──(long polling)──▶ bot ─┐
                                  │  en proceso, sin HTTP
HTTP (FastAPI) ──▶ agente ────────┼──▶ ChatService
                                  │     clasificar → recuperar → decidir → ejecutar → (few-shot) → redactar → trazar
                                  │        │            │                     │
                                  │      reglas      Qdrant               herramienta de
                                  │      + LLM      (corpus, fewshot)     disponibilidad
                                  │                    ▲
                                  │      embeddings bge-m3 (Ollama local)
                                  │
Cloudflare R2 ──(cron 5 h)──▶ agente: SyncService ──▶ corpus/ ──▶ reindexado incremental
                                  │
                                  └──▶ LLM vía OpenRouter (clasificador y redacción)
```

| Servicio (docker compose) | Qué hace |
|---|---|
| `agente` | API FastAPI en `127.0.0.1:8000`. Es el único que ejecuta el cron de sincronización con R2. |
| `bot` | Bot de Telegram por long polling (no necesita webhook ni HTTPS público). Misma lógica que `/chat`. |
| `qdrant` | Base vectorial: colecciones `corpus` y `fewshot`. |
| `ollama` | Solo embeddings `bge-m3` (1024 dim, coseno). |
| `ollama-init` | Ejecución única: descarga `bge-m3` (y modelos LLM solo si `LLM_PROVIDER=ollama`). |

**Modelos:** el LLM recomendado es `openai/gpt-4o-mini` vía OpenRouter (`LLM_PROVIDER=openrouter`). `LLM_PROVIDER=ollama` existe para un LLM local, pero no cabe en un servidor pequeño (ver [Despliegue](#despliegue-en-un-vps)).

## Cómo decide

1. **Clasificar.** Primero reglas deterministas: números + palabras de disponibilidad → `calculo`; saludo, agradecimiento o "¿qué puedes hacer?" → `directo`. Si ninguna aplica, el LLM (temperatura 0, salida JSON) elige **solo** entre `conceptual`, `patron` y `tradeoff`, con una confianza de 0 a 1.
2. **Recuperar** (solo `conceptual`/`patron`/`tradeoff`): top-k de Qdrant, descartando lo que tenga score < `RAG_MIN_SCORE`.
3. **Decidir** ([decision.py](app/modules/agent/decision.py)) — gana la primera regla que aplica:

| Regla | Condición | Acción |
|---|---|---|
| R1 | tipo `calculo` | **TOOL**: extraer topología → calcular → el LLM explica el JSON |
| R2 | tipo `directo` | **DIRECTO**: presentación fija |
| R3 | confianza < 0.5 | **ACLARAR**: pedir que reformule, con ejemplos |
| R4 | `conceptual`/`patron`/`tradeoff` con fragmentos relevantes | **RAG**: responder citando |
| R5 | `conceptual`/`patron`/`tradeoff` sin fragmentos relevantes | **DIRECTO**: "No encuentro esto en el corpus" |

Si el extractor no puede deducir la topología (por ejemplo, "3 nodos al 99%" sin decir cómo se conectan), pide los datos en vez de suponerlos. Si cualquier etapa falla, la traza registra `etapa: error` y el usuario recibe un mensaje amable.

**Memoria:** se guardan las últimas 3 interacciones por chat y se pasan al LLM de redacción. `/reset` la borra.

## Puesta en marcha (local)

Requisitos: Docker con Compose v2, una cuenta de OpenRouter y un bot de Telegram (token de @BotFather).

```bash
cp .env.example .env
# Edita .env como mínimo con:
#   LLM_PROVIDER=openrouter
#   OPENROUTER_API_KEY=...
#   LLM_MODEL_CLASSIFIER=openai/gpt-4o-mini
#   LLM_MODEL_ANSWER=openai/gpt-4o-mini
#   TELEGRAM_BOT_TOKEN=...
#   ADMIN_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')

docker compose up -d --build
docker compose logs -f ollama-init           # espera a que termine el pull de bge-m3
curl http://localhost:8000/health            # {"status":"ok","qdrant":true,"ollama":true,"llm":true}

KEY="X-API-Key: $(grep '^ADMIN_API_KEY=' .env | cut -d= -f2-)"
curl -X POST http://localhost:8000/rag/ingest -H "$KEY" \
     -H "Content-Type: application/json" -d '{"reset": true}'    # indexa corpus/ y docs/adr/
curl -X POST http://localhost:8000/fewshot/index                  # indexa el banco few-shot
```

Después escribe `/start` al bot. La documentación interactiva de la API está en http://localhost:8000/docs.

## Configuración

Todas las variables están en [.env.example](.env.example). Las importantes:

| Variable | Por defecto | Para qué |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Usa `openrouter` salvo que tengas GPU/RAM para un LLM local |
| `OPENROUTER_API_KEY` | — | Obligatoria con `openrouter` |
| `LLM_MODEL_CLASSIFIER` / `LLM_MODEL_ANSWER` | — | Obligatorias. Probado con `openai/gpt-4o-mini` |
| `TELEGRAM_BOT_TOKEN` | — | Token del bot |
| `RAG_TOP_K` / `RAG_MIN_SCORE` | `5` / `0.40` | Fragmentos recuperados y similitud mínima para usarlos |
| `FEWSHOT_ENABLED` / `FEWSHOT_N` | `true` / `3` | Ejemplos few-shot en la redacción |
| `STORAGE_BACKEND` | `mock` | `r2` para Cloudflare R2; `mock` simula el bucket en `data/mock_r2/` |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`, `R2_PREFIX` | — / `corpus/` | Credenciales de R2 (ver [docs/storage-r2.md](docs/storage-r2.md)) |
| `SYNC_ENABLED` / `SYNC_INTERVAL_HOURS` / `SYNC_ON_STARTUP` | `true` / `5` / `true` | Cron de sincronización con R2 |
| `ADMIN_API_KEY` | — | Protege `/sync/*` y `POST /rag/ingest`. Sin valor, esos endpoints responden 503 |

## Endpoints

🔒 = requiere la cabecera `X-API-Key: <ADMIN_API_KEY>`.

| Método y ruta | Para qué |
|---|---|
| `POST /chat` | Lo mismo que el bot: `{"chat_id": "...", "texto": "..."}` → respuesta, fuentes, acción e id de traza |
| `GET /health` | Estado de Qdrant, Ollama y el LLM |
| `POST /rag/ingest` 🔒 | Reindexa todo `corpus/` y `docs/adr/`. `{"reset": true}` recrea la colección |
| `GET /rag/search?q=...&k=5` | Fragmentos recuperados (depuración) |
| `GET /rag/stats` | Puntos y documentos indexados |
| `POST /llm/ask?debug=true` | RAG directo, sin clasificador (depuración; `debug` añade `finish_reason` y tokens) |
| `POST /agent/debug` | Clasificación, decisión y topología extraída, sin redactar respuesta |
| `POST /tools/availability` | La calculadora de disponibilidad, con la topología en JSON |
| `POST /fewshot/index` | Valida `fewshot/bank/*.yaml` y reconstruye la colección `fewshot` |
| `POST /fewshot/compare` | La misma pregunta redactada sin y con few-shot, lado a lado |
| `POST /sync/run` 🔒 | Sincroniza con R2 ahora (`?background=true` → 202) |
| `GET /sync/status` 🔒 | Última sincronización, si hay una en curso y la próxima ejecución del cron |
| `GET /sync/history?limit=10` 🔒 | Historial de sincronizaciones |
| `GET /sync/remote` 🔒 | Qué hay en el bucket, sin descargar |

**Comandos del bot:** `/start` (presentación), `/help` (ejemplos por tipo) y `/reset` (borra la memoria del chat).

## Corpus

- Formatos: `.pdf` (por página) y `.md` (por sección), en `corpus/`. Los ADR de `docs/adr/*.md` también se indexan si tienen contenido real (más de `ADR_MIN_CHARS`).
- Cada documento se registra en [corpus/fuentes.md](corpus/fuentes.md) con su referencia y licencia. Los PDF no se versionan.
- **En producción el corpus llega desde Cloudflare R2:** subes los archivos al bucket (dashboard o `rclone`) y el servidor descarga y reindexa solo lo que cambió, cada 5 h o con `POST /sync/run`. Si un archivo desaparece de R2, también desaparece del índice. Lo que ya estaba en `corpus/` y no vino de R2 no se toca. Guía completa en [docs/storage-r2.md](docs/storage-r2.md).

## Few-shot dinámico

`app/modules/fewshot/bank/{conceptual,patron,tradeoff,calculo}.yaml` contiene pares pregunta → respuesta ideal. Para cada pregunta se eligen los `FEWSHOT_N` ejemplos más parecidos **del mismo tipo**, completando con otros tipos si faltan, y se insertan como turnos user/assistant antes de la pregunta real (solo en RAG y TOOL).

- Ahora hay 3 ejemplos por tipo como plantilla; el objetivo es llegar a unos 25 por tipo.
- Tras editar el banco: `POST /fewshot/index` (si el YAML no es válido, responde 422 indicando fichero y campo).
- Para medir el efecto: `POST /fewshot/compare {"pregunta": "..."}`.
- Las preguntas del banco no pueden coincidir con `eval/preguntas.json` (lo comprueba un test).

## Trazas

Cada consulta añade una línea a `data/traces/AAAA-MM-DD.jsonl` con: pregunta, clasificación (tipo, confianza, origen), decisión y regla, fragmentos (documento, página y score), entrada y salida de la herramienta, ids few-shot, respuesta, modelo, latencia por etapa y total, y error si lo hubo. Las respuestas del bot terminan con `id: xxxxxxxx` para encontrarlas:

```bash
grep '"traza_id":"xxxxxxxx' data/traces/$(date -u +%F).jsonl | jq '{clasificacion, decision, latencias_ms, error}'
```

## Tests

La imagen no incluye `tests/`; se copian al contenedor y se ejecutan allí:

```bash
docker compose exec agente rm -rf /app/tests && docker compose cp tests/. agente:/app/tests
docker compose exec agente python -m pytest -q
```

No hacen llamadas de red: LLM, embeddings, Qdrant y R2 están simulados (R2 con `moto`).

## Despliegue en un VPS

Medido con todo el stack limitado a 1 vCPU:

| Recurso | Consumo | Mínimo recomendado |
|---|---|---|
| RAM | ~3.35 GB con bge-m3 cargado (Ollama ~2.8 GB) | 4 GB + 2 GB de swap |
| Disco | ~14 GB (la imagen de Ollama pesa 9.7 GB) | 30 GB |
| CPU | embedding + búsqueda 0.25 s | 1 vCPU |
| Latencia `/chat` | RAG ~4.3 s, cálculo ~5 s (casi todo es OpenRouter) | — |

Condiciones: `LLM_PROVIDER=openrouter` (un LLM local no cabe) y swap activo:

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

La API solo escucha en `127.0.0.1:8000`. El bot no necesita puertos abiertos. Si expones la API, hazlo detrás de un proxy con HTTPS y no publiques los puertos de Qdrant ni de Ollama.

## Actualizar una instalación

```bash
git pull
docker compose up -d --build agente bot      # reconstruye la imagen (y reinstala dependencias si cambiaron)
docker compose ps && curl -s localhost:8000/health
curl -s -X POST localhost:8000/fewshot/index # solo si cambió el banco few-shot
```

La sincronización con R2 se lanza sola al arrancar (`SYNC_ON_STARTUP=true`). Para forzarla: `curl -X POST localhost:8000/sync/run -H "X-API-Key: ..."`.

## Evaluación

- **Separación entrenamiento/evaluación:** las preguntas de `eval/preguntas.json` no pueden aparecer en el banco few-shot.
- **hit@k** ([eval/hit_at_k.py](eval/hit_at_k.py)) y la **comparación agente vs. baseline** ([eval/comparacion.md](eval/comparacion.md), [eval/criterio_comparacion.md](eval/criterio_comparacion.md)): **pendientes**. El script está sin implementar y las preguntas y tablas están vacías.

## Decisiones de arquitectura (ADRs)

| ADR | Tema | Estado |
|---|---|---|
| [ADR-001](docs/adr/ADR-001-modelo-base.md) | Modelo base | Plantilla sin redactar |
| [ADR-002](docs/adr/ADR-002-fragmentacion-indexacion.md) | Fragmentación e indexación | Plantilla sin redactar |
| [ADR-003](docs/adr/ADR-003-logica-decision.md) | Lógica de decisión (R1–R5) | Plantilla sin redactar |
| [ADR-004](docs/adr/ADR-004-canal-telegram-long-polling.md) | Canal Telegram con long polling | Plantilla sin redactar |

## Estructura

```
app/
  main.py            API FastAPI + lifespan (cron de sincronización)
  bot_main.py        bot de Telegram
  core/              configuración, dependencias (deps.py), health
  modules/
    agent/           clasificador, decisión R1–R5, extractor de topología, /agent/debug
    chat/            orquestador ChatService, memoria por chat, textos fijos, /chat
    rag/             ingesta (PDF/MD), recuperador, /rag/*
    llm/             clientes OpenRouter/Ollama, prompt RAG, /llm/ask
    tools/           calculadora de disponibilidad
    fewshot/         banco YAML, selector, /fewshot/*
    storage/         clientes R2 y mock, SyncService, cron, /sync/*
    telegram/        handlers y formateo HTML
    traces/          trazas JSONL
corpus/              documentos (los PDF no se versionan)
docs/                ADRs y guía de R2
eval/                evaluación (pendiente)
scripts/mock_r2.py   simula subidas y borrados en R2
tests/               pytest
data/                generado: trazas, manifiesto e historial de sync, bucket mock (no se versiona)
```

## Pendientes conocidos

- Redactar los 4 ADRs y la evaluación (hit@k, comparación con baseline).
- Quitar del texto las citas que no corresponden a ningún fragmento recuperado: hoy se filtran de "Fuentes", pero siguen en la respuesta.
- Pasar `pytest` y `moto` a un `requirements-dev.txt` para aligerar la imagen.
- Completar el banco few-shot hasta unos 25 ejemplos por tipo.
- `data/` lo crean los contenedores como `root`: para escribir ahí desde el host, `sudo chown -R $USER data`.
