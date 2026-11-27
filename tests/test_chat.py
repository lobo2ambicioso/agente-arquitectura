"""ChatService con dependencias mockeadas: cada acción, errores por etapa, memoria por chat y /reset."""

import json

import pytest
from fastapi.testclient import TestClient

from app.core.deps import get_chat_service
from app.main import app
from app.modules.agent.classifier import Classifier
from app.modules.agent.extractor import TopologyExtractor
from app.modules.agent.schemas import Accion, Clasificacion, TipoPregunta
from app.modules.chat.memory import MemoriaChat
from app.modules.chat.prompts import (
    EJEMPLO_TOPOLOGIA,
    EJEMPLOS,
    MENSAJE_ERROR,
    MENSAJE_PRESENTACION,
    MENSAJE_RESET,
    SYSTEM_PROMPT_HERRAMIENTA,
)
from app.modules.chat.schemas import FUENTE_HERRAMIENTA, ChatRequest
from app.modules.chat.service import ChatService
from app.modules.embeddings.client import EmbeddingsError
from app.modules.fewshot.schemas import EjemploFewShot, SeleccionFewShot
from app.modules.llm.client import LLMClient, LLMError
from app.modules.llm.prompts import NO_ENCONTRADO, PREFIJO_EJEMPLO, SYSTEM_PROMPT_RAG
from app.modules.rag.schemas import Fragmento
from app.modules.tools.availability import AvailabilityService
from app.modules.tools.schemas import AvailabilityRequest
from app.modules.traces.store import TraceStore

MIN_SCORE = 0.40

TOPOLOGIA = {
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


# ---------------------------------------------------------------- dobles


class LLMFalso(LLMClient):
    """Responde según el system prompt y registra las llamadas."""

    proveedor = "fake"
    modelo = "fake-answer"

    def __init__(self, respuesta: str = "Respuesta [a.pdf, p. 3].", error: Exception | None = None) -> None:
        self.respuesta = respuesta
        self.error = error
        self.llamadas: list[dict] = []

    def generar(self, system, mensajes, temperatura=0.2, max_tokens=1024) -> str:
        self.llamadas.append({"system": system, "mensajes": mensajes, "temperatura": temperatura})
        if self.error:
            raise self.error
        return self.respuesta


class ClassifierFijo(Classifier):
    def __init__(self, tipo: TipoPregunta, confianza: float = 0.9, error: Exception | None = None) -> None:
        self.clasificacion = Clasificacion(tipo=tipo, confianza=confianza, razon="test", origen="llm")
        self.error = error

    def clasificar(self, texto: str) -> Clasificacion:
        if self.error:
            raise self.error
        return self.clasificacion


class RetrieverFalso:
    def __init__(self, fragmentos: list[Fragmento] | None = None, error: Exception | None = None) -> None:
        self.fragmentos = fragmentos or []
        self.error = error
        self.llamadas: list[str] = []

    def search(self, q: str, k: int | None = None) -> list[Fragmento]:
        self.llamadas.append(q)
        if self.error:
            raise self.error
        return self.fragmentos


class ExtractorFijo(TopologyExtractor):
    def __init__(self, topologia: dict | None) -> None:
        self.topologia = AvailabilityRequest.model_validate(topologia) if topologia else None
        self.llamadas = 0

    def extraer_topologia(self, texto: str) -> AvailabilityRequest | None:
        self.llamadas += 1
        return self.topologia


def frag(score: float, doc: str = "a.pdf", pag: str = "p. 3") -> Fragmento:
    return Fragmento(documento=doc, seccion_pagina=pag, texto="texto del corpus", score=score)


class SelectorFalso:
    """Devuelve ejemplos fijos del tipo pedido y registra las llamadas."""

    def __init__(self, ejemplos: list[EjemploFewShot] | None = None, error: Exception | None = None) -> None:
        self.ejemplos = ejemplos or []
        self.error = error
        self.llamadas: list[tuple[str, TipoPregunta]] = []

    def seleccionar(self, pregunta: str, tipo: TipoPregunta, n: int | None = None) -> SeleccionFewShot:
        self.llamadas.append((pregunta, tipo))
        if self.error:
            raise self.error
        return SeleccionFewShot(ejemplos=self.ejemplos)


def ejemplo(id_: str, tipo: TipoPregunta = TipoPregunta.CONCEPTUAL) -> EjemploFewShot:
    return EjemploFewShot(id=id_, tipo=tipo, pregunta=f"pregunta {id_}", respuesta_ideal=f"respuesta ideal {id_}")


@pytest.fixture
def montar(tmp_path):
    def _montar(
        tipo: TipoPregunta = TipoPregunta.CONCEPTUAL,
        confianza: float = 0.9,
        fragmentos: list[Fragmento] | None = None,
        topologia: dict | None = TOPOLOGIA,
        llm: LLMFalso | None = None,
        classifier_error: Exception | None = None,
        retriever_error: Exception | None = None,
        memoria: MemoriaChat | None = None,
        selector: SelectorFalso | None = None,
        fewshot_enabled: bool = False,
    ):
        llm = llm or LLMFalso()
        retriever = RetrieverFalso(fragmentos, retriever_error)
        extractor = ExtractorFijo(topologia)
        store = TraceStore(tmp_path)
        service = ChatService(
            ClassifierFijo(tipo, confianza, classifier_error),
            retriever,
            extractor,
            AvailabilityService(),
            llm,
            store,
            memoria or MemoriaChat(),
            selector or SelectorFalso(),
            min_score=MIN_SCORE,
            fewshot_enabled=fewshot_enabled,
        )
        return service, llm, retriever, extractor, store

    return _montar


def req(texto: str = "¿Qué es X?", chat_id: str = "42") -> ChatRequest:
    return ChatRequest(chat_id=chat_id, texto=texto)


# ---------------------------------------------------------------- RAG


def test_rag_filtra_por_min_score_y_cita(montar) -> None:
    service, llm, retriever, _, store = montar(fragmentos=[frag(0.6), frag(0.3, doc="bajo.pdf")])
    resp = service.responder(req("¿Qué es el ocultamiento de información?"))

    assert resp.accion == Accion.RAG
    assert resp.respuesta == "Respuesta [a.pdf, p. 3]."
    assert [(f.documento, f.seccion_pagina) for f in resp.fuentes] == [("a.pdf", "p. 3")]
    assert llm.llamadas[0]["system"] == SYSTEM_PROMPT_RAG
    assert "bajo.pdf" not in llm.llamadas[0]["mensajes"][0]["content"]

    traza = store.leer()[0]
    assert traza.traza_id == resp.traza_id and traza.chat_id == "42"
    assert traza.decision.regla == "R4" and traza.error is None
    assert [f.documento for f in traza.fragmentos] == ["a.pdf"]
    assert {"clasificar", "recuperar", "decidir", "redactar", "total"} <= set(traza.latencias_ms)
    assert traza.respuesta == resp.respuesta and traza.modelo == "fake-answer"


def test_rag_sin_fragmentos_relevantes_es_r5_sin_llm(montar) -> None:
    service, llm, _, _, store = montar(tipo=TipoPregunta.PATRON, fragmentos=[frag(0.2)])
    resp = service.responder(req("¿Cuándo usar Saga?"))
    assert resp.accion == Accion.DIRECTO
    assert resp.respuesta.startswith(NO_ENCONTRADO) and "reformular" in resp.respuesta
    assert llm.llamadas == []
    assert store.leer()[0].decision.regla == "R5"


# ---------------------------------------------------------------- TOOL


def test_tool_ok_redacta_con_el_json_de_la_herramienta(montar) -> None:
    llm = LLMFalso("La disponibilidad es 99.95%.")
    service, llm, retriever, extractor, store = montar(tipo=TipoPregunta.CALCULO, llm=llm)
    resp = service.responder(req(f"Tengo {EJEMPLO_TOPOLOGIA}, ¿qué disponibilidad tengo?"))

    assert resp.accion == Accion.TOOL
    assert resp.fuentes == [FUENTE_HERRAMIENTA]
    assert retriever.llamadas == []  # CALCULO no consulta el corpus

    llamada = llm.llamadas[0]
    assert llamada["system"] == SYSTEM_PROMPT_HERRAMIENTA and llamada["temperatura"] == 0.0
    contenido = llamada["mensajes"][-1]["content"]
    resultado = json.loads(contenido.split("resultado:\n", 1)[1])
    assert set(resultado) >= {"porcentaje", "nueves", "downtime_anual_horas", "downtime_mensual_minutos", "puntos_unicos_falla"}
    assert resultado["puntos_unicos_falla"] == ["bd"]

    traza = store.leer()[0]
    assert traza.tool_input["topologia"]["nombre"] == "sistema"
    assert traza.tool_output == resultado
    assert {"extraer", "calcular", "redactar"} <= set(traza.latencias_ms)


def test_tool_sin_topologia_pide_aclarar_con_ejemplo(montar) -> None:
    service, llm, _, extractor, store = montar(tipo=TipoPregunta.CALCULO, topologia=None)
    resp = service.responder(req("¿Qué disponibilidad tiene mi sistema de 3 cosas?"))
    assert resp.accion == Accion.ACLARAR
    assert EJEMPLO_TOPOLOGIA in resp.respuesta
    assert llm.llamadas == [] and extractor.llamadas == 1
    traza = store.leer()[0]
    assert traza.decision.regla == "R1" and traza.tool_input is None and traza.tool_output is None


# ---------------------------------------------------------------- DIRECTO / ACLARAR


def test_directo_respuesta_fija_sin_llm(montar) -> None:
    service, llm, retriever, _, _ = montar(tipo=TipoPregunta.DIRECTO)
    resp = service.responder(req("hola"))
    assert resp.accion == Accion.DIRECTO and resp.respuesta == MENSAJE_PRESENTACION
    assert resp.respuesta.count("\n• ") >= 6  # 3 capacidades + 3 ejemplos
    assert llm.llamadas == [] and retriever.llamadas == []


@pytest.mark.parametrize("tipo", [TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF])
def test_aclarar_con_ejemplos_del_tipo(montar, tipo: TipoPregunta) -> None:
    service, llm, _, _, store = montar(tipo=tipo, confianza=0.3, fragmentos=[frag(0.9)])
    resp = service.responder(req("¿eso?"))
    assert resp.accion == Accion.ACLARAR and "reformular" in resp.respuesta
    assert all(e in resp.respuesta for e in EJEMPLOS[tipo])
    assert llm.llamadas == []
    assert store.leer()[0].decision.regla == "R3"


# ---------------------------------------------------------------- errores por etapa


@pytest.mark.parametrize(
    ("kw", "etapa"),
    [
        ({"classifier_error": LLMError("OpenRouter respondió 500")}, "clasificar"),
        ({"retriever_error": EmbeddingsError("Ollama caído")}, "recuperar"),
        ({"fragmentos": [frag(0.9)], "llm": LLMFalso(error=LLMError("respuesta vacía"))}, "redactar"),
        ({"tipo": TipoPregunta.CALCULO, "llm": LLMFalso(error=LLMError("timeout"))}, "redactar"),
    ],
)
def test_error_en_una_etapa_queda_en_la_traza_y_responde_amable(montar, kw: dict, etapa: str) -> None:
    service, _, _, _, store = montar(**kw)
    resp = service.responder(req())
    assert resp.respuesta == MENSAJE_ERROR and resp.accion == Accion.DIRECTO and resp.fuentes == []
    traza = store.leer()[0]
    assert traza.error.startswith(f"{etapa}: ")
    assert etapa in traza.latencias_ms and "total" in traza.latencias_ms
    assert traza.respuesta == MENSAJE_ERROR


def test_fallo_al_guardar_traza_no_rompe(montar) -> None:
    service, *_ = montar(tipo=TipoPregunta.DIRECTO)

    class StoreRoto(TraceStore):
        def guardar(self, traza):
            raise OSError("disco lleno")

    service._traces = StoreRoto("x")
    assert service.responder(req("hola")).respuesta == MENSAJE_PRESENTACION


# ---------------------------------------------------------------- memoria y /reset


def test_memoria_guarda_ultimas_3_por_chat() -> None:
    m = MemoriaChat(por_chat=3)
    for i in range(5):
        m.agregar("a", f"p{i}", f"r{i}")
    m.agregar("b", "otra", "x")
    assert [i.pregunta for i in m.historial("a")] == ["p2", "p3", "p4"]
    assert [i.pregunta for i in m.historial("b")] == ["otra"]
    assert m.historial("nadie") == []


def test_memoria_limite_de_chats() -> None:
    m = MemoriaChat(por_chat=3, max_chats=2)
    m.agregar("a", "1", "1")
    m.agregar("b", "1", "1")
    m.agregar("a", "2", "2")  # 'a' pasa a ser el más reciente
    m.agregar("c", "1", "1")  # expulsa 'b'
    assert m.historial("b") == [] and len(m.historial("a")) == 2


def test_historial_llega_al_llm_de_redaccion_rag(montar) -> None:
    service, llm, retriever, _, _ = montar(fragmentos=[frag(0.9)])
    service.responder(req("¿Qué es ATAM?"))
    service.responder(req("¿Y quién lo creó?"))

    contenido = llm.llamadas[1]["mensajes"][0]["content"]
    assert "Conversación previa" in contenido and "NO es una fuente" in contenido
    assert "Usuario: ¿Qué es ATAM?" in contenido
    assert contenido.endswith("Pregunta actual: ¿Y quién lo creó?")
    assert retriever.llamadas[1] == "¿Y quién lo creó?"  # la búsqueda usa solo la pregunta


def test_historial_llega_al_llm_de_redaccion_tool(montar) -> None:
    memoria = MemoriaChat()
    memoria.agregar("42", "hola", "¡Hola!")
    service, llm, *_ = montar(tipo=TipoPregunta.CALCULO, memoria=memoria)
    service.responder(req("2 web en paralelo..."))
    mensajes = llm.llamadas[0]["mensajes"]
    assert mensajes[:2] == [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "¡Hola!"}]


def test_memoria_separada_por_chat_y_sin_errores(montar) -> None:
    memoria = MemoriaChat()
    service, *_ = montar(fragmentos=[frag(0.9)], memoria=memoria)
    service.responder(req("p1", chat_id="1"))
    service.responder(req("p2", chat_id="2"))
    assert [i.pregunta for i in memoria.historial("1")] == ["p1"]

    roto, *_ = montar(classifier_error=LLMError("x"), memoria=memoria)
    roto.responder(req("falla", chat_id="1"))
    assert [i.pregunta for i in memoria.historial("1")] == ["p1"]  # los errores no se memorizan


def test_reset_borra_la_memoria(montar) -> None:
    memoria = MemoriaChat()
    service, llm, *_ = montar(fragmentos=[frag(0.9)], memoria=memoria)
    service.responder(req("¿Qué es ATAM?"))
    resp = service.responder(req("/reset"))
    assert resp.respuesta == MENSAJE_RESET and memoria.historial("42") == []
    service.responder(req("¿Qué es CQRS?"))
    assert "Conversación previa" not in llm.llamadas[-1]["mensajes"][0]["content"]

    service.responder(req("otra"))
    service.reset("42")
    assert memoria.historial("42") == []


# ---------------------------------------------------------------- POST /chat


def test_post_chat_usa_chat_service(montar) -> None:
    service, *_ = montar(tipo=TipoPregunta.DIRECTO)
    app.dependency_overrides[get_chat_service] = lambda: service
    try:
        resp = TestClient(app).post("/chat", json={"chat_id": "7", "texto": "hola"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 200
    body = resp.json()
    assert body["accion"] == "directo" and body["fuentes"] == [] and len(body["traza_id"]) == 32


# ---------------------------------------------------------------- few-shot en la redacción


def test_fewshot_rag_inserta_pares_antes_de_la_pregunta(montar) -> None:
    selector = SelectorFalso([ejemplo("conceptual-001"), ejemplo("conceptual-002")])
    service, llm, _, _, store = montar(fragmentos=[frag(0.9)], selector=selector, fewshot_enabled=True)
    resp = service.responder(req("¿Qué es el ocultamiento de información?"))

    assert resp.accion == Accion.RAG
    assert selector.llamadas == [("¿Qué es el ocultamiento de información?", TipoPregunta.CONCEPTUAL)]
    mensajes = llm.llamadas[0]["mensajes"]
    assert [m["role"] for m in mensajes] == ["user", "assistant", "user", "assistant", "user"]
    assert mensajes[0]["content"] == PREFIJO_EJEMPLO + "pregunta conceptual-001"
    assert mensajes[1]["content"] == "respuesta ideal conceptual-001"
    assert mensajes[-1]["content"].startswith("Fragmentos del corpus:")  # la pregunta real va al final

    traza = store.leer()[0]
    assert traza.fewshot_enabled is True
    assert traza.fewshot_ids == ["conceptual-001", "conceptual-002"]
    assert "fewshot" in traza.latencias_ms


def test_fewshot_tool_usa_banco_calculo_y_va_antes_del_historial(montar) -> None:
    memoria = MemoriaChat()
    memoria.agregar("42", "hola", "¡Hola!")
    selector = SelectorFalso([ejemplo("calculo-001", TipoPregunta.CALCULO)])
    service, llm, _, _, store = montar(
        tipo=TipoPregunta.CALCULO, memoria=memoria, selector=selector, fewshot_enabled=True
    )
    service.responder(req("2 web en paralelo..."))

    assert selector.llamadas[0][1] == TipoPregunta.CALCULO
    mensajes = llm.llamadas[0]["mensajes"]
    assert mensajes[0]["content"].startswith(PREFIJO_EJEMPLO)  # 1) ejemplo
    assert mensajes[2] == {"role": "user", "content": "hola"}  # 2) historial
    assert "resultado:" in mensajes[-1]["content"]  # 3) pregunta real con el JSON
    assert store.leer()[0].fewshot_ids == ["calculo-001"]


def test_fewshot_desactivado_no_selecciona(montar) -> None:
    selector = SelectorFalso([ejemplo("conceptual-001")])
    service, llm, _, _, store = montar(fragmentos=[frag(0.9)], selector=selector, fewshot_enabled=False)
    service.responder(req())
    assert selector.llamadas == []
    assert len(llm.llamadas[0]["mensajes"]) == 1
    traza = store.leer()[0]
    assert traza.fewshot_enabled is False and traza.fewshot_ids == []


@pytest.mark.parametrize(
    ("kw", "tipo"),
    [
        ({"tipo": TipoPregunta.DIRECTO}, "directo"),
        ({"confianza": 0.2, "fragmentos": [frag(0.9)]}, "aclarar"),
        ({"fragmentos": [frag(0.1)]}, "r5"),
        ({"tipo": TipoPregunta.CALCULO, "topologia": None}, "tool sin topología"),
    ],
)
def test_fewshot_no_se_usa_sin_redaccion_llm(montar, kw: dict, tipo: str) -> None:
    selector = SelectorFalso([ejemplo("x")])
    service, _, _, _, store = montar(selector=selector, fewshot_enabled=True, **kw)
    service.responder(req("algo"))
    assert selector.llamadas == []
    assert store.leer()[0].fewshot_ids == []


def test_fallo_del_selector_redacta_sin_ejemplos(montar) -> None:
    selector = SelectorFalso(error=RuntimeError("colección fewshot no existe"))
    service, llm, _, _, store = montar(fragmentos=[frag(0.9)], selector=selector, fewshot_enabled=True)
    resp = service.responder(req())
    assert resp.accion == Accion.RAG and resp.respuesta == "Respuesta [a.pdf, p. 3]."
    assert len(llm.llamadas[0]["mensajes"]) == 1
    traza = store.leer()[0]
    assert traza.error.startswith("fewshot: RuntimeError") and "sin ejemplos" in traza.error
    assert traza.fewshot_ids == []


# ---------------------------------------------------------------- comparación con / sin few-shot


def test_comparar_rag_misma_preparacion_dos_redacciones(montar) -> None:
    selector = SelectorFalso([ejemplo("conceptual-001")])
    service, llm, retriever, _, store = montar(fragmentos=[frag(0.9)], selector=selector, fewshot_enabled=False)
    out = service.comparar("¿Qué es el ocultamiento de información?")

    assert out.decision.regla == "R4"
    assert len(retriever.llamadas) == 1  # se recupera una sola vez
    assert len(llm.llamadas) == 2
    sin, con = llm.llamadas
    assert len(sin["mensajes"]) == 1 and len(con["mensajes"]) == 3
    assert sin["mensajes"][-1] == con["mensajes"][-1]  # misma pregunta real y mismos fragmentos
    assert out.sin_fewshot.fewshot_ids == [] and out.con_fewshot.fewshot_ids == ["conceptual-001"]
    assert [f.documento for f in out.con_fewshot.fuentes] == ["a.pdf"]
    assert store.leer() == []  # la comparación no ensucia las trazas del chat


def test_comparar_tool_calcula_una_vez(montar) -> None:
    selector = SelectorFalso([ejemplo("calculo-001", TipoPregunta.CALCULO)])
    service, llm, _, extractor, _ = montar(tipo=TipoPregunta.CALCULO, selector=selector)
    out = service.comparar("2 web en paralelo...")
    assert extractor.llamadas == 1 and len(llm.llamadas) == 2
    assert out.con_fewshot.fuentes == [FUENTE_HERRAMIENTA]


def test_comparar_directo_sin_llm(montar) -> None:
    selector = SelectorFalso([ejemplo("x")])
    service, llm, *_ = montar(tipo=TipoPregunta.DIRECTO, selector=selector)
    out = service.comparar("hola")
    assert out.sin_fewshot == out.con_fewshot and out.sin_fewshot.respuesta == MENSAJE_PRESENTACION
    assert llm.llamadas == [] and selector.llamadas == []


def test_post_fewshot_compare(montar) -> None:
    from app.modules.fewshot.selector import FewShotNoIndexado

    service, *_ = montar(fragmentos=[frag(0.9)], selector=SelectorFalso([ejemplo("conceptual-001")]))
    roto, *_ = montar(fragmentos=[frag(0.9)], selector=SelectorFalso(error=FewShotNoIndexado("ejecuta /fewshot/index")))
    try:
        app.dependency_overrides[get_chat_service] = lambda: service
        body = TestClient(app).post("/fewshot/compare", json={"pregunta": "¿Qué es X?"}).json()
        app.dependency_overrides[get_chat_service] = lambda: roto
        resp_roto = TestClient(app).post("/fewshot/compare", json={"pregunta": "¿Qué es X?"})
    finally:
        app.dependency_overrides.clear()
    assert set(body) == {"pregunta", "clasificacion", "decision", "sin_fewshot", "con_fewshot"}
    assert body["con_fewshot"]["fewshot_ids"] == ["conceptual-001"]
    assert resp_roto.status_code == 409 and "/fewshot/index" in resp_roto.json()["detail"]
