"""Evaluación hit@k del recuperador sobre eval/preguntas.json."""

from pathlib import Path


def cargar_preguntas(ruta: Path) -> list[dict]:
    """Leerá el JSON de preguntas de evaluación."""
    raise NotImplementedError


def hit(fragmentos_documentos: list[str], documento_fuente: str) -> bool:
    """Devolverá True si el documento fuente aparece entre los documentos recuperados."""
    raise NotImplementedError


def hit_at_k(ruta_preguntas: Path, k: int) -> float:
    """Calculará la proporción de preguntas cuyo documento fuente aparece en el top-k."""
    raise NotImplementedError


def main() -> None:
    """CLI: python -m eval.hit_at_k --k 5 (imprimirá hit@k global y por pregunta)."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
