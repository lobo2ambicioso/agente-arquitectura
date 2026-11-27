# Corpus en Cloudflare R2

El corpus (PDF y Markdown) vive en un bucket de **Cloudflare R2**. Los archivos se suben **a mano**
(dashboard de Cloudflare o `rclone`); el servidor **solo descarga** y reindexa lo que cambió:

```
tú ──(dashboard / rclone)──▶ R2: <bucket>/corpus/*.pdf|*.md
                                   │  cada 5 h, al arrancar o con POST /sync/run
                                   ▼
                     servicio "agente": SyncService
                       ├─ nuevos / etag distinto → descarga a corpus/ y reindexa ese documento
                       ├─ ya no está en R2       → borra el archivo y sus chunks de Qdrant
                       └─ sin cambios            → nada
```

- Solo se sincronizan `.pdf` y `.md` **en la raíz** del prefijo (`corpus/`); lo demás se ignora con aviso.
- Lo que ya había en `corpus/` y **no vino de R2** (no figura en `data/sync_manifest.json`) **nunca se borra**.
- El cron corre solo en el servicio `agente`, nunca en el `bot`, y nunca hay dos sincronizaciones a la vez.
- Historial de cada ejecución: `data/sync_history.jsonl` (y `GET /sync/history`).

## 1. Crear el bucket

1. Cloudflare dashboard → **R2 Object Storage** → **Create bucket**.
2. Nombre, por ejemplo `agente-arquitectura-corpus`. Ubicación automática. Sin acceso público.
3. Copia tu **Account ID** (aparece en la página de R2, a la derecha, o en la URL del dashboard).

## 2. Crear el API token

1. R2 → **Manage R2 API Tokens** → **Create API token**.
2. Permisos: **Object Read & Write**.
3. **Specify bucket(s)** → solo el bucket del corpus.
4. TTL: el que prefieras. Crea el token.
5. Copia **Access Key ID** y **Secret Access Key** (el secreto solo se muestra una vez).

> El servidor solo necesita leer. *Object Read & Write* permite además usar el mismo token con `rclone`
> para subir. Si quieres mínimo privilegio, crea dos tokens: *Object Read* para el servidor y
> *Object Read & Write* solo en tu máquina.

## 3. Variables del `.env`

```dotenv
STORAGE_BACKEND=r2                     # r2 | mock (por defecto mock)
R2_ACCOUNT_ID=<account id>
R2_ACCESS_KEY_ID=<access key id>
R2_SECRET_ACCESS_KEY=<secret access key>
R2_BUCKET=agente-arquitectura-corpus
R2_PREFIX=corpus/

SYNC_ENABLED=true                      # false: no se programa nada
SYNC_INTERVAL_HOURS=5
SYNC_ON_STARTUP=true                   # una sync en segundo plano al arrancar

ADMIN_API_KEY=<cadena larga aleatoria> # protege /sync/* y POST /rag/ingest
```

El endpoint se calcula solo: `https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com`, región `auto`, firma S3 v4.
Genera la clave de administración con:

```bash
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
```

Sin `ADMIN_API_KEY`, los endpoints protegidos responden **503** (nunca quedan abiertos).
Aplica los cambios con `docker compose up -d agente`.

## 4. Subir archivos

**Dashboard:** bucket → **Upload** → entra en la carpeta `corpus/` (créala si no existe) y arrastra los PDF/MD.

**rclone** (`~/.config/rclone/rclone.conf`):

```ini
[r2]
type = s3
provider = Cloudflare
access_key_id = <access key id>
secret_access_key = <secret access key>
endpoint = https://<account id>.r2.cloudflarestorage.com
acl = private
```

```bash
rclone copy ./corpus r2:agente-arquitectura-corpus/corpus --include "*.{pdf,md}" --progress   # subir/actualizar
rclone ls r2:agente-arquitectura-corpus/corpus                                               # ver qué hay
rclone deletefile r2:agente-arquitectura-corpus/corpus/viejo.pdf                             # quitar un documento
```

> `rclone copy` no borra en destino. Si usas `rclone sync`, lo que no esté en tu carpeta local **se borrará de R2**
> y, en la siguiente sincronización, también del servidor.

## 5. Forzar o consultar la sincronización

```bash
KEY='X-API-Key: <ADMIN_API_KEY>'
curl -X POST http://localhost:8000/sync/run -H "$KEY"                      # ahora mismo; devuelve el resumen
curl -X POST "http://localhost:8000/sync/run?background=true" -H "$KEY"    # 202 y corre en segundo plano
curl http://localhost:8000/sync/status -H "$KEY"                           # última, en curso, próxima ejecución
curl "http://localhost:8000/sync/history?limit=10" -H "$KEY"
curl http://localhost:8000/sync/remote -H "$KEY"                           # qué hay en R2 (sin descargar)
```

Resumen de ejemplo:

```json
{"estado": "ok", "disparado_por": "manual", "nuevos": 1, "actualizados": 0, "eliminados": 0,
 "sin_cambios": 5, "ignorados": 0, "errores": [], "duracion_s": 0.52,
 "archivos": {"nuevos": ["strangler_fig.pdf"]}}
```

`estado`: `ok`, `con_errores` (algún archivo falló; se reintenta en la siguiente), `error` (no se pudo
listar el bucket o no hay Qdrant) o `en_curso` (ya había otra sincronización; no se hizo nada).

## 6. Probar sin credenciales (`STORAGE_BACKEND=mock`)

El mock simula el bucket en `data/mock_r2/corpus/` con el mismo contrato (etag md5, fecha de modificación).
`scripts/mock_r2.py` hace de "persona que sube o borra en el dashboard":

```bash
KEY="X-API-Key: $(grep '^ADMIN_API_KEY=' .env | cut -d= -f2-)"

# 1. Alguien sube un PDF a "R2" (la ruta es dentro del contenedor; ./data está montado)
docker compose exec agente python scripts/mock_r2.py subir data/demo/strangler_fig.pdf
# 2. Sincronizar → "nuevos": 1
curl -s -X POST localhost:8000/sync/run -H "$KEY" | jq '{nuevos, eliminados, errores}'
# 3. Ya se encuentra
curl -s -G localhost:8000/rag/search --data-urlencode "q=¿Cuándo usar Strangler Fig?" | jq '.[].documento'
# 4. Alguien lo borra de "R2"
docker compose exec agente python scripts/mock_r2.py borrar strangler_fig.pdf
# 5. Sincronizar → "eliminados": 1 y sus chunks salen de Qdrant
curl -s -X POST localhost:8000/sync/run -H "$KEY" | jq '{nuevos, eliminados, errores}'
docker compose exec agente python scripts/mock_r2.py listar
```

Para meter un archivo del host en el contenedor: `docker compose cp ./mi.pdf agente:/app/data/demo/mi.pdf`.
