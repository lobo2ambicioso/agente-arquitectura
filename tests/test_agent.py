"""Clasificador (reglas y LLM mockeado), extractor de topología, trazas y POST /agent/debug."""

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.core.deps import get_classifier, get_extractor, get_llm_classifier, get_retriever, get_trace_store
from app.main import app
from app.modules.agent.classifier import SYSTEM_PROMPT_CLASIFICADOR, Classifier, clasificar_por_reglas
from app.modules.agent.extractor import TopologyExtractor
from app.modules.agent.schemas import Clasificacion, Decision, TipoPregunta
from app.modules.llm.client import LLMClient, LLMError
from app.modules.rag.schemas import Fragmento
from app.modules.tools.schemas import AvailabilityRequest, Paralelo, Serie
from app.modules.traces.schemas import FragmentoTraza, Traza
from app.modules.traces.store import TraceStore


class GuionLLM(LLMClient):
    """Devuelve las respuestas en orden y registra cada llamada."""

    proveedor = "fake"
    modelo = "fake-clf"

    def __init__(self, *respuestas: str) -> None:
        self.respuestas = list(respuestas)
        self.llamadas: list[dict] = []

    def generar(self, system, mensajes, temperatura=0.2, max_tokens=1024) -> str:
        self.llamadas.append({"system": system, "mensajes": mensajes, "temperatura": temperatura})
        return self.respuestas.pop(0)


# ---------------------------------------------------------------- reglas del clasificador (sin LLM)


@pytest.mark.parametrize(
    "texto",
    [
        "Tengo 2 servidores web en paralelo de 99.9% y una BD de 99.95% en serie, ¿qué disponibilidad tengo?",
        "¿Cuántos nueves tiene un sistema de 99.99%?",
        "MTBF de 1000 h y MTTR de 2 h",
        "3 réplicas de 99% cada una",
        "uptime del 99.5% al mes",
        "Dos componentes en SERIE de 0.99",
    ],
)
def test_regla_calculo(texto: str) -> None:
    c = clasificar_por_reglas(texto)
    assert c is not None and c.tipo == TipoPregunta.CALCULO
    assert c.origen == "reglas" and c.confianza == 1.0


@pytest.mark.parametrize(
    "texto",
    [
        "¿Qué es la disponibilidad?",  # palabra clave sin números
        "Tengo 3 microservicios, ¿cómo los despliego?",  # números sin palabra clave
        "¿Cómo se calcula un sistema en paralelo?",
    ],
)
def test_regla_calculo_exige_numero_y_palabra(texto: str) -> None:
    assert clasificar_por_reglas(texto) is None


@pytest.mark.parametrize(
    "texto", ["hola", "Hola!", "¡Buenas tardes!", "gracias", "Muchas gracias por la ayuda", "¿Qué puedes hacer?", "¿quién eres?"]
)
def test_regla_directo(texto: str) -> None:
    c = clasificar_por_reglas(texto)
    assert c is not None and c.tipo == TipoPregunta.DIRECTO and c.origen == "reglas"


@pytest.mark.parametrize("texto", ["hola, ¿qué es ATAM?", "gracias, ¿y cuándo usar CQRS?", "¿Qué es el ocultamiento de información?"])
def test_regla_directo_no_captura_preguntas_reales(texto: str) -> None:
    assert clasificar_por_reglas(texto) is None


def test_reglas_no_llaman_al_llm() -> None:
    llm = GuionLLM()
    assert Classifier(llm).clasificar("hola").tipo == TipoPregunta.DIRECTO
    assert llm.llamadas == []


# ---------------------------------------------------------------- clasificador con LLM mockeado


def test_llm_json_valido() -> None:
    llm = GuionLLM('{"tipo": "tradeoff", "confianza": 0.85, "razon": "Compara dos estilos."}')
    c = Classifier(llm).clasificar("¿Monolito o microservicios para un equipo de 3 personas?")
    assert c == Clasificacion(tipo=TipoPregunta.TRADEOFF, confianza=0.85, razon="Compara dos estilos.", origen="llm")
    assert llm.llamadas[0]["temperatura"] == 0.0
    system = llm.llamadas[0]["system"]
    assert "¿Qué es ATAM?" in system and "¿Cuándo usar CQRS?" in system and "Monolito vs microservicios" in system


@pytest.mark.parametrize(
    "salida", ['```json\n{"tipo": "PATRON", "confianza": 0.9, "razon": "r"}\n```', '{"tipo": "Patrón", "confianza": 0.9, "razon": "r"}']
)
def test_llm_tolera_fences_y_mayusculas(salida: str) -> None:
    assert Classifier(GuionLLM(salida)).clasificar("¿Cuándo usar CQRS?").tipo == TipoPregunta.PATRON


def test_llm_json_invalido_reintenta_con_el_error() -> None:
    llm = GuionLLM("es conceptual", '{"tipo": "conceptual", "confianza": 0.8, "razon": "Definición."}')
    c = Classifier(llm).clasificar("¿Qué es ATAM?")
    assert c.tipo == TipoPregunta.CONCEPTUAL and c.origen == "llm"
    assert len(llm.llamadas) == 2
    reintento = llm.llamadas[1]["mensajes"]
    assert reintento[1] == {"role": "assistant", "content": "es conceptual"}
    assert "JSON válido" in reintento[2]["content"]


def test_llm_solo_elige_entre_conceptual_patron_tradeoff() -> None:
    assert '"tipo": "<conceptual|patron|tradeoff>"' in SYSTEM_PROMPT_CLASIFICADOR
    assert "directo" not in SYSTEM_PROMPT_CLASIFICADOR and "calculo" not in SYSTEM_PROMPT_CLASIFICADOR


def test_llm_que_devuelve_directo_reintenta() -> None:
    """Caso real: gpt-4o-mini clasificó 'receta del gazpacho' como directo con confianza 0.0."""
    llm = GuionLLM(
        '{"tipo": "directo", "confianza": 0.0, "razon": "No trata de arquitectura."}',
        '{"tipo": "conceptual", "confianza": 0.1, "razon": "Fuera de tema."}',
    )
    c = Classifier(llm).clasificar("¿Cuál es la receta del gazpacho?")
    assert (c.tipo, c.confianza, c.origen) == (TipoPregunta.CONCEPTUAL, 0.1, "llm")
    assert "conceptual, patron o tradeoff" in llm.llamadas[1]["mensajes"][-1]["content"]


@pytest.mark.parametrize("tipo", ["directo", "calculo"])
def test_llm_insiste_en_tipo_de_reglas_cae_en_fallback(tipo: str) -> None:
    salida = f'{{"tipo": "{tipo}", "confianza": 0.9, "razon": "r"}}'
    c = Classifier(GuionLLM(salida, salida)).clasificar("¿algo?")
    assert (c.tipo, c.confianza, c.origen) == (TipoPregunta.CONCEPTUAL, 0.3, "reglas")


@pytest.mark.parametrize(
    "malas",
    [
        ("nada", "tampoco"),
        ('{"tipo": "otro", "confianza": 0.9, "razon": "r"}', '{"tipo": "conceptual", "confianza": 1.7, "razon": "r"}'),
    ],
)
def test_llm_falla_dos_veces_fallback_conceptual(malas: tuple[str, str]) -> None:
    llm = GuionLLM(*malas)
    c = Classifier(llm).clasificar("¿algo raro?")
    assert (c.tipo, c.confianza, c.origen) == (TipoPregunta.CONCEPTUAL, 0.3, "reglas")
    assert len(llm.llamadas) == 2


# ---------------------------------------------------------------- extractor


TOPOLOGIA_OK = {
    "topologia": {
        "tipo": "serie",
        "nombre": "sistema",
        "elementos": [
            {
                "tipo": "paralelo",
                "nombre": "web",
                "elementos": [
                    {"tipo": "componente", "nombre": "web1", "disponibilidad": 0.999},
                    {"tipo": "componente", "nombre": "web2", "disponibilidad": 0.999},
                ],
            },
            {"tipo": "componente", "nombre": "bd", "disponibilidad": 0.9995},
        ],
    }
}


def test_extractor_valido() -> None:
    llm = GuionLLM(json.dumps(TOPOLOGIA_OK))
    req = TopologyExtractor(llm).extraer_topologia("2 web en paralelo de 99.9% y BD 99.95% en serie")
    assert isinstance(req, AvailabilityRequest)
    assert isinstance(req.topologia, Serie) and isinstance(req.topologia.elementos[0], Paralelo)
    assert req.horas_periodo == 8760
    assert llm.llamadas[0]["temperatura"] == 0.0
    assert llm.llamadas[0]["system"].count("Ejemplo ") == 3


def test_extractor_invalido_reintenta_pasando_el_error() -> None:
    # Paralelo con 1 elemento: no valida.
    malo = {"topologia": {"tipo": "paralelo", "nombre": "p", "elementos": [{"tipo": "componente", "nombre": "a", "disponibilidad": 0.9}]}}
    llm = GuionLLM(json.dumps(malo), json.dumps(TOPOLOGIA_OK))
    req = TopologyExtractor(llm).extraer_topologia("x")
    assert req is not None and req.topologia.nombre == "sistema"
    error = llm.llamadas[1]["mensajes"][-1]["content"]
    assert "al menos 2 elementos" in error


def test_extractor_disponibilidad_como_porcentaje_reintenta() -> None:
    malo = {"topologia": {"tipo": "componente", "nombre": "a", "disponibilidad": 99.9}}
    llm = GuionLLM(json.dumps(malo), "{no json")
    assert TopologyExtractor(llm).extraer_topologia("x") is None
    assert "(0, 1]" in llm.llamadas[1]["mensajes"][-1]["content"]


def test_extractor_falta_informacion_devuelve_none_sin_reintentar() -> None:
    """Caso real: '3 nodos al 99%' no dice si van en serie o en paralelo; antes el LLM suponía paralelo."""
    llm = GuionLLM('{"falta": "No se indica si los 3 nodos están en serie o en paralelo."}')
    assert TopologyExtractor(llm).extraer_topologia("¿Qué disponibilidad tiene un sistema de 3 nodos al 99%?") is None
    assert len(llm.llamadas) == 1
    assert '{"falta":' in llm.llamadas[0]["system"]


def test_extractor_falla_dos_veces_devuelve_none() -> None:
    llm = GuionLLM("no sé", "sigo sin saber")
    assert TopologyExtractor(llm).extraer_topologia("¿?") is None
    assert len(llm.llamadas) == 2


# ---------------------------------------------------------------- trazas


def _traza(**kw) -> Traza:
    base = {
        "traza_id": TraceStore.nuevo_id(),
        "timestamp": datetime(2026, 11, 27, 10, 30, tzinfo=timezone.utc),
        "pregunta": "¿Qué es ATAM?",
    }
    return Traza(**{**base, **kw})


def test_traza_se_escribe_en_jsonl_del_dia(tmp_path) -> None:
    store = TraceStore(tmp_path / "traces")
    traza = _traza(
        clasificacion=Clasificacion(tipo=TipoPregunta.CONCEPTUAL, confianza=0.9, razon="r", origen="llm"),
        decision=Decision(accion="rag", motivo="m", regla="R4"),
        fragmentos=[FragmentoTraza(documento="a.pdf", seccion_pagina="p. 3", score=0.61)],
        tool_input={"x": 1},
        tool_output={"y": 2},
        respuesta="ATAM es...",
        modelo="m",
        latencias_ms={"clasificar": 12, "recuperar": 40},
    )
    ruta = store.guardar(traza)
    assert ruta == tmp_path / "traces" / "2026-11-27.jsonl"

    lineas = ruta.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1
    d = json.loads(lineas[0])
    assert set(d) >= {
        "traza_id", "timestamp", "pregunta", "clasificacion", "decision", "fragmentos",
        "tool_input", "tool_output", "respuesta", "modelo", "latencias_ms", "error",
    }
    assert d["decision"]["regla"] == "R4"
    assert d["fragmentos"] == [{"documento": "a.pdf", "seccion_pagina": "p. 3", "score": 0.61}]
    assert d["latencias_ms"] == {"clasificar": 12, "recuperar": 40}


def test_trazas_append_y_un_fichero_por_dia(tmp_path) -> None:
    store = TraceStore(tmp_path)
    store.guardar(_traza(pregunta="uno"))
    store.guardar(_traza(pregunta="dos"))
    store.guardar(_traza(pregunta="tres", timestamp=datetime(2026, 11, 28, tzinfo=timezone.utc), error="boom"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-11-27.jsonl", "2026-11-28.jsonl"]
    assert [t.pregunta for t in store.leer()] == ["uno", "dos", "tres"]
    assert [t.pregunta for t in store.leer(limite=1)] == ["tres"]
    assert store.leer(limite=1)[0].error == "boom"


def test_nuevo_id_unico() -> None:
    assert len({TraceStore.nuevo_id() for _ in range(100)}) == 100


# ---------------------------------------------------------------- POST /agent/debug


class FakeRetriever:
    def __init__(self, fragmentos: list[Fragmento] | None = None) -> None:
        self.fragmentos = fragmentos or []
        self.llamadas: list[str] = []

    def search(self, q: str, k: int | None = None) -> list[Fragmento]:
        self.llamadas.append(q)
        return self.fragmentos


@pytest.fixture
def api(tmp_path):
    def _montar(llm: LLMClient, retriever: FakeRetriever | None = None) -> tuple[TestClient, TraceStore]:
        store = TraceStore(tmp_path)
        app.dependency_overrides[get_llm_classifier] = lambda: llm
        app.dependency_overrides[get_classifier] = lambda: Classifier(llm)
        app.dependency_overrides[get_extractor] = lambda: TopologyExtractor(llm)
        app.dependency_overrides[get_retriever] = lambda: retriever or FakeRetriever()
        app.dependency_overrides[get_trace_store] = lambda: store
        return TestClient(app), store

    yield _montar
    app.dependency_overrides.clear()


def test_debug_calculo_extrae_topologia_sin_consultar_corpus(api) -> None:
    retriever = FakeRetriever()
    cliente, store = api(GuionLLM(json.dumps(TOPOLOGIA_OK)), retriever)
    resp = cliente.post("/agent/debug", json={"texto": "2 servidores en paralelo de 99.9% y BD de 99.95% en serie"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["clasificacion"]["tipo"] == "calculo" and body["clasificacion"]["origen"] == "reglas"
    assert body["decision"] == {"accion": "tool", "motivo": body["decision"]["motivo"], "regla": "R1"}
    assert body["topologia"]["topologia"]["tipo"] == "serie"
    assert retriever.llamadas == []
    traza = store.leer()[0]
    assert traza.traza_id == body["traza_id"] and traza.tool_input["topologia"]["nombre"] == "sistema"
    assert set(traza.latencias_ms) == {"clasificar", "extraer"}


def test_debug_conceptual_con_fragmentos_va_a_rag(api) -> None:
    frag = Fragmento(documento="articulo_3.pdf", seccion_pagina="p. 4", texto="information hiding", score=0.6)
    llm = GuionLLM('{"tipo": "conceptual", "confianza": 0.9, "razon": "Definición."}')
    cliente, store = api(llm, FakeRetriever([frag]))
    body = cliente.post("/agent/debug", json={"texto": "¿Qué es el ocultamiento de información?"}).json()
    assert body["decision"]["regla"] == "R4" and body["topologia"] is None
    assert store.leer()[0].fragmentos == [FragmentoTraza(documento="articulo_3.pdf", seccion_pagina="p. 4", score=0.6)]


def test_debug_sin_fragmentos_va_a_r5(api) -> None:
    llm = GuionLLM('{"tipo": "patron", "confianza": 0.9, "razon": "r"}')
    body = api(llm, FakeRetriever([]))[0].post("/agent/debug", json={"texto": "¿Cuándo usar Saga?"}).json()
    assert (body["decision"]["accion"], body["decision"]["regla"]) == ("directo", "R5")


def test_debug_saludo(api) -> None:
    llm = GuionLLM()
    body = api(llm)[0].post("/agent/debug", json={"texto": "hola"}).json()
    assert body["decision"]["regla"] == "R2" and llm.llamadas == []


def test_debug_error_llm_502_y_traza_con_error(api) -> None:
    class Roto(GuionLLM):
        def generar(self, *a, **kw) -> str:
            raise LLMError("OpenRouter respondió 500")

    cliente, store = api(Roto())
    resp = cliente.post("/agent/debug", json={"texto": "¿Qué es ATAM?"})
    assert resp.status_code == 502
    assert store.leer()[0].error == "OpenRouter respondió 500"


def test_debug_validacion(api) -> None:
    assert api(GuionLLM())[0].post("/agent/debug", json={"texto": ""}).status_code == 422
