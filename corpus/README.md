# Corpus

Documentos de referencia sobre Arquitectura de Software usados por el RAG.

- Formatos: `.pdf` (se indexa por página) y `.md` (por sección). El resto se ignora.
- Los `*.pdf` están en `.gitignore`: no se versionan.
- Este `README.md` y `fuentes.md` están excluidos de la ingesta (`INGEST_EXCLUDE`).

## Opción A: Cloudflare R2 (producción)

Sube los archivos al bucket, en `corpus/`, con el dashboard o con `rclone`. El servidor los descarga aquí y reindexa solo lo que cambió, cada 5 h o al momento con `POST /sync/run`. Guía completa: [docs/storage-r2.md](../docs/storage-r2.md).

## Opción B: carpeta local (desarrollo)

1. Copia los documentos en esta carpeta.
2. Registra cada documento en [fuentes.md](fuentes.md) con su referencia completa y licencia.
3. Lanza la ingesta (requiere `ADMIN_API_KEY`):

   ```bash
   KEY="X-API-Key: $(grep '^ADMIN_API_KEY=' .env | cut -d= -f2-)"
   curl -X POST http://localhost:8000/rag/ingest -H "$KEY" \
        -H "Content-Type: application/json" -d '{"reset": false}'
   ```

   `"reset": true` recrea la colección. Úsalo si renombras o borras archivos a mano: sin `reset`, los chunks de los archivos que ya no existen se quedan en el índice.

4. Comprueba la recuperación:

   ```bash
   curl -G http://localhost:8000/rag/search --data-urlencode "q=patrón circuit breaker" -d k=5
   ```
