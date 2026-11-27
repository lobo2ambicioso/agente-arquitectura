"""Banco few-shot (carga y validación YAML), selector (por tipo + relleno) y prompts con ejemplos."""

import json
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.core.deps import get_fewshot_selector
from app.main import app
from app.modules.agent.schemas import TipoPregunta
from app.modules.embeddings.client import EmbeddingsClient
from app.modules.fewshot.schemas import TIPOS_BANCO, EjemploFewShot
from app.modules.fewshot.selector import BancoInvalido, FewShotNoIndexado, FewShotSelector, cargar_banco
from app.modules.llm.prompts import PREFIJO_EJEMPLO, build_rag_mensajes, mensajes_fewshot
from app.modules.rag.schemas import Fragmento

BANCO_REAL = Path("app/modules/fewshot/bank")


# ---------------------------------------------------------------- banco real


def test_banco_real_valida_y_tiene_los_4_tipos() -> None:
    banco = cargar_banco(BANCO_REAL)
    por_tipo = {t: [e for e in banco.values() if e.tipo == t] for t in TIPOS_BANCO}
    assert all(len(ejemplos) >= 3 for ejemplos in por_tipo.values()), {t.value: len(e) for t, e in por_tipo.items()}
    assert all(e.id.startswith(e.tipo.value + "-") for e in banco.values())


def test_banco_no_se_solapa_con_eval() -> None:
    """Separación entrenamiento/evaluación: ninguna pregunta del banco puede estar en eval/preguntas.json."""
    evaluacion = {" ".join(p["pregunta"].lower().split()) for p in json.loads(Path("eval/preguntas.json").read_text())}
    banco = {" ".join(e.pregunta.lower().split()) for e in cargar_banco(BANCO_REAL).values()}
    assert not (banco & (evaluacion - {""}))


def test_banco_no_contiene_las_preguntas_de_demo() -> None:
    preguntas = {e.pregunta for e in cargar_banco(BANCO_REAL).values()}
    assert "¿Qué es el ocultamiento de información?" not in preguntas


# ---------------------------------------------------------------- validación


def _escribir(directorio: Path, nombre: str, contenido: str) -> None:
    (directorio / nombre).write_text(textwrap.dedent(contenido), encoding="utf-8")


EJEMPLO_OK = """
    tipo: conceptual
    ejemplos:
      - id: conceptual-001
        tipo: conceptual
        pregunta: "¿Qué es X?"
        respuesta_ideal: "X es..."
"""


def test_carga_minima_con_valores_por_defecto(tmp_path: Path) -> None:
    _escribir(tmp_path, "conceptual.yaml", EJEMPLO_OK)
    e = cargar_banco(tmp_path)["conceptual-001"]
    assert e.fuentes == [] and e.notas == ""


@pytest.mark.parametrize(
    ("nombre", "contenido", "mensaje"),
    [
        ("conceptual.yaml", EJEMPLO_OK.replace('    respuesta_ideal: "X es..."\n', ""), "respuesta_ideal"),
        ("conceptual.yaml", EJEMPLO_OK + '        extra: "no permitido"\n', "extra"),
        ("conceptual.yaml", EJEMPLO_OK.replace("pregunta: \"¿Qué es X?\"", 'pregunta: ""'), "pregunta"),
        ("conceptual.yaml", EJEMPLO_OK.replace("        tipo: conceptual", "        tipo: patron"), "tipo distinto"),
        ("patron.yaml", EJEMPLO_OK, "no coincide con el nombre del fichero"),
        ("conceptual.yaml", EJEMPLO_OK.replace("tipo: conceptual", "tipo: directo"), "no tiene banco"),
        ("conceptual.yaml", "tipo: conceptual\nejemplos: []\n", "ejemplos"),
        ("conceptual.yaml", "tipo: [sin cerrar\n", "conceptual.yaml"),
    ],
)
def test_yaml_invalido(tmp_path: Path, nombre: str, contenido: str, mensaje: str) -> None:
    _escribir(tmp_path, nombre, contenido)
    with pytest.raises(BancoInvalido, match=mensaje):
        cargar_banco(tmp_path)


def test_id_duplicado_entre_ficheros(tmp_path: Path) -> None:
    _escribir(tmp_path, "conceptual.yaml", EJEMPLO_OK)
    _escribir(tmp_path, "patron.yaml", EJEMPLO_OK.replace("conceptual\n", "patron\n").replace("tipo: conceptual", "tipo: patron"))
    with pytest.raises(BancoInvalido, match="duplicado 'conceptual-001'"):
        cargar_banco(tmp_path)


def test_directorio_vacio(tmp_path: Path) -> None:
    with pytest.raises(BancoInvalido, match="No hay ficheros"):
        cargar_banco(tmp_path)


# ---------------------------------------------------------------- selector (Qdrant en memoria)


class EmbeddingPalabras(EmbeddingsClient):
    """Vector = presencia de 'alfa', 'beta', 'gamma' (+ epsilon): similitudes conocidas y deterministas."""

    PALABRAS = ("alfa", "beta", "gamma")

    def __init__(self) -> None:
        self.llamadas: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return len(self.PALABRAS)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.llamadas.append(texts)
        return [[(1.0 if p in t.lower() else 0.0) + 0.01 for p in self.PALABRAS] for t in texts]


def _banco_prueba(directorio: Path) -> None:
    def fichero(tipo: str, ejemplos: list[tuple[str, str]]) -> None:
        cuerpo = "".join(
            f'  - {{id: {i}, tipo: {tipo}, pregunta: "{p}", respuesta_ideal: "r {i}"}}\n' for i, p in ejemplos
        )
        (directorio / f"{tipo}.yaml").write_text(f"tipo: {tipo}\nejemplos:\n{cuerpo}", encoding="utf-8")

    fichero("conceptual", [("c-alfa", "concepto alfa"), ("c-beta", "concepto beta")])
    fichero("patron", [("p-alfa", "patrón alfa"), ("p-gamma", "patrón gamma")])
    fichero("tradeoff", [("t-alfagamma", "alfa contra gamma")])
    fichero("calculo", [("k-beta", "cálculo beta")])


@pytest.fixture
def selector(tmp_path: Path) -> FewShotSelector:
    _banco_prueba(tmp_path)
    settings = Settings(
        _env_file=None,
        llm_model_classifier="c",
        llm_model_answer="a",
        fewshot_bank_dir=tmp_path,
        qdrant_fewshot_collection="fewshot_test",
        fewshot_n=3,
    )
    return FewShotSelector(settings, EmbeddingPalabras(), QdrantClient(":memory:"))


def test_sin_indexar_avisa(selector: FewShotSelector) -> None:
    with pytest.raises(FewShotNoIndexado, match="POST /fewshot/index"):
        selector.seleccionar("alfa", TipoPregunta.CONCEPTUAL)


def test_indexar_resume_por_tipo(selector: FewShotSelector) -> None:
    out = selector.indexar()
    assert out.ejemplos == 6 and out.coleccion == "fewshot_test"
    assert out.por_tipo == {"conceptual": 2, "patron": 2, "tradeoff": 1, "calculo": 1}
    assert selector.indexar().ejemplos == 6  # reindexar recrea, no duplica


def test_selecciona_solo_del_tipo_ordenado_por_similitud(selector: FewShotSelector) -> None:
    selector.indexar()
    assert selector.seleccionar("¿qué es gamma?", TipoPregunta.PATRON, n=2).ids == ["p-gamma", "p-alfa"]
    assert selector.seleccionar("¿qué es gamma?", TipoPregunta.PATRON, n=1).ids == ["p-gamma"]


def test_completa_con_otros_tipos_si_faltan(selector: FewShotSelector) -> None:
    selector.indexar()
    # conceptual solo tiene 2: el tercero es el más parecido a "alfa" de los demás tipos (p-alfa, no t-alfagamma).
    sel = selector.seleccionar("algo de alfa", TipoPregunta.CONCEPTUAL)
    assert sel.ids == ["c-alfa", "c-beta", "p-alfa"]
    assert all(isinstance(e, EjemploFewShot) for e in sel.ejemplos)


def test_tipo_sin_ejemplos_usa_solo_relleno(selector: FewShotSelector) -> None:
    selector.indexar()
    assert len(selector.seleccionar("beta", TipoPregunta.DIRECTO, n=2).ids) == 2


def test_n_cero_no_consulta(selector: FewShotSelector) -> None:
    assert selector.seleccionar("alfa", TipoPregunta.CONCEPTUAL, n=0).ids == []


def test_recarga_el_banco_si_otro_proceso_reindexo(selector: FewShotSelector, tmp_path: Path) -> None:
    selector.indexar()
    (tmp_path / "calculo.yaml").write_text(
        'tipo: calculo\nejemplos:\n  - {id: k-nuevo, tipo: calculo, pregunta: "cálculo beta", respuesta_ideal: "r"}\n',
        encoding="utf-8",
    )
    otro = FewShotSelector.__new__(FewShotSelector)
    otro.__dict__.update(selector.__dict__ | {"_banco": None})
    otro.indexar()  # el "otro proceso" reindexa con el YAML nuevo
    assert selector.seleccionar("beta", TipoPregunta.CALCULO, n=1).ids == ["k-nuevo"]


def test_post_fewshot_index(selector: FewShotSelector) -> None:
    app.dependency_overrides[get_fewshot_selector] = lambda: selector
    try:
        resp = TestClient(app).post("/fewshot/index")
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 200 and resp.json()["ejemplos"] == 6


def test_post_fewshot_index_banco_invalido(tmp_path: Path) -> None:
    (tmp_path / "conceptual.yaml").write_text("tipo: conceptual\nejemplos: []\n", encoding="utf-8")
    settings = Settings(_env_file=None, llm_model_classifier="c", llm_model_answer="a", fewshot_bank_dir=tmp_path)
    roto = FewShotSelector(settings, EmbeddingPalabras(), QdrantClient(":memory:"))
    app.dependency_overrides[get_fewshot_selector] = lambda: roto
    try:
        resp = TestClient(app).post("/fewshot/index")
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 422 and "conceptual.yaml" in resp.json()["detail"]


# ---------------------------------------------------------------- prompts y config


def test_build_rag_mensajes_sin_ejemplos_no_cambia() -> None:
    frag = Fragmento(documento="a.pdf", seccion_pagina="p. 1", texto="t", score=0.9)
    assert len(build_rag_mensajes("q", [frag])) == 1


def test_mensajes_fewshot_son_pares_user_assistant() -> None:
    e = EjemploFewShot(id="x-1", tipo=TipoPregunta.PATRON, pregunta=" ¿P? ", respuesta_ideal=" R ")
    assert mensajes_fewshot([e]) == [
        {"role": "user", "content": PREFIJO_EJEMPLO + "¿P?"},
        {"role": "assistant", "content": "R"},
    ]


def test_config_fewshot() -> None:
    s = Settings(_env_file=None, llm_model_classifier="c", llm_model_answer="a")
    assert (s.fewshot_enabled, s.fewshot_n, s.qdrant_fewshot_collection) == (True, 3, "fewshot")
    assert Settings(_env_file=None, llm_model_classifier="c", llm_model_answer="a", fewshot_enabled="false").fewshot_enabled is False
