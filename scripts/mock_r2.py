"""Simula subidas/borrados manuales en R2 sobre el bucket mock (MOCK_R2_DIR/R2_PREFIX).

Uso (dentro del contenedor, que comparte ./data con el host):
    docker compose exec agente python scripts/mock_r2.py listar
    docker compose exec agente python scripts/mock_r2.py subir data/demo/mi_doc.pdf [--nombre otro.pdf]
    docker compose exec agente python scripts/mock_r2.py borrar mi_doc.pdf

Después: POST /sync/run (o esperar al cron) para que el servidor descargue y reindexe.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.modules.storage.client import MockStorageClient, StorageError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bucket R2 simulado (STORAGE_BACKEND=mock)")
    sub = parser.add_subparsers(dest="comando", required=True)
    p_subir = sub.add_parser("subir", help="Sube un archivo local al bucket mock")
    p_subir.add_argument("archivo", type=Path)
    p_subir.add_argument("--nombre", help="Nombre en el bucket (por defecto, el del archivo)")
    p_borrar = sub.add_parser("borrar", help="Borra un objeto del bucket mock")
    p_borrar.add_argument("nombre")
    sub.add_parser("listar", help="Lista el bucket mock")
    args = parser.parse_args(argv)

    settings = get_settings()
    bucket = MockStorageClient(settings.mock_r2_dir, settings.r2_prefix)
    destino = f"{settings.mock_r2_dir}/{settings.r2_prefix.strip('/')}"
    try:
        if args.comando == "subir":
            if not args.archivo.is_file():
                print(f"No existe el archivo: {args.archivo}", file=sys.stderr)
                return 1
            nombre = args.nombre or args.archivo.name
            bucket.subir(nombre, args.archivo.read_bytes())
            print(f"Subido: {nombre} -> {destino}/{nombre}")
        elif args.comando == "borrar":
            bucket.borrar(args.nombre)
            print(f"Borrado: {args.nombre}")
        objetos = bucket.listar()
        print(f"\nBucket mock ({destino}): {len(objetos)} objeto(s)")
        for o in objetos:
            print(f"  {o.nombre:40} {o.tamano:>9} B  etag={o.etag[:12]}  {o.modificado:%Y-%m-%d %H:%M:%S}")
    except StorageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
