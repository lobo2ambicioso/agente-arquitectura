"""Configuración común de tests.

Settings valida al arrancar que el LLM esté configurado. Se fijan valores de prueba
ANTES de importar la app para que los tests no dependan del .env real (ni del que
docker compose inyecta en el contenedor). Las variables de entorno tienen prioridad
sobre el fichero .env.
"""

import os

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL_CLASSIFIER"] = "modelo-test-clasificador"
os.environ["LLM_MODEL_ANSWER"] = "modelo-test-respuesta"
os.environ["OPENROUTER_API_KEY"] = ""
os.environ["OLLAMA_URL"] = "http://ollama-test.invalid:11434"
os.environ["QDRANT_URL"] = "http://qdrant-test.invalid:6333"
# Sincronización: backend mock, sin cron (los tests que lo necesiten crean su propio scheduler).
os.environ["STORAGE_BACKEND"] = "mock"
os.environ["SYNC_ENABLED"] = "false"
os.environ["ADMIN_API_KEY"] = "clave-admin-test"
for _var in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
    os.environ.pop(_var, None)
