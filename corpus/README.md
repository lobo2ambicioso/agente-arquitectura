# Corpus

Documentos de referencia sobre Arquitectura de Software usados por el RAG.

## Cómo cargar documentos

1. Copia los documentos (PDF, Markdown o TXT) en esta carpeta.
   - Los `*.pdf` están en `.gitignore`: no se versionan.
2. Registra cada documento en [fuentes.md](fuentes.md) con su referencia completa y licencia.
3. Lanza la ingesta:

   ```bash
   curl -X POST http://localhost:8000/rag/ingest \
        -H "Content-Type: application/json" \
        -d '{"recrear_coleccion": false}'
   ```

4. Comprueba la recuperación:

   ```bash
   curl "http://localhost:8000/rag/search?q=patron%20circuit%20breaker&k=5"
   ```
