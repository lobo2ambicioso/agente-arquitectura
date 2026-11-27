"""Tests del módulo LLM: clientes, fábrica, config, prompts, servicio, router y health. Sin red real."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from pydantic import ValidationError

from app.core.config import Settings
from app.core.deps import get_answer_service, get_retriever
from app.core.health import check_llm
from app.main import app
from app.modules.llm.client import (
    LLMClient,
    LLMError,
    OllamaLLMClient,
    OpenRouterLLMClient,
    create_llm_client,
    es_modelo_razonamiento,
)
from app.modules.llm.prompts import NO_ENCONTRADO, SYSTEM_PROMPT_RAG, build_rag_mensajes
from app.modules.llm.schemas import Generacion
from app.modules.llm.service import AnswerService, extraer_citas, fuentes_citadas
from app.modules.rag.retriever import ColeccionNoExiste
from app.modules.rag.schemas import Fragmento


def _settings(**kw) -> Settings:
    base = {"_env_file": None, "llm_model_classifier": "clf", "llm_model_answer": "ans", "llm_provider": "ollama"}
    return Settings(**{**base, **kw})


def frag(documento: str, ubicacion: str, texto: str = "texto") -> Fragmento:
    return Fragmento(documento=documento, seccion_pagina=ubicacion, texto=texto, score=0.9)


# ---------------------------------------------------------------- OpenRouter


def _completion(contenido: str | None, usage: bool = True, finish_reason: str = "stop") -> dict:
    cuerpo = {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": contenido}, "finish_reason": finish_reason}],
    }
    if usage:
        cuerpo["usage"] = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    return cuerpo


def _openrouter(handler, model: str = "org/modelo") -> OpenRouterLLMClient:
    sdk = OpenAI(
        api_key="sk-test",
        base_url="http://openrouter.test/api/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return OpenRouterLLMClient(api_key="sk-test", model=model, client=sdk)


def test_openrouter_exito_envia_system_y_mensajes() -> None:
    recibido = {}

    def handler(req: httpx.Request) -> httpx.Response:
        recibido["url"] = str(req.url)
        recibido["body"] = json.loads(req.content)
        return httpx.Response(200, json=_completion("  Respuesta  "))

    out = _openrouter(handler).generar("SYS", [{"role": "user", "content": "hola"}], temperatura=0.5, max_tokens=50)

    assert out == "Respuesta"
    assert recibido["url"].endswith("/chat/completions")
    body = recibido["body"]
    assert body["model"] == "org/modelo"
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hola"}]
    assert body["temperature"] == 0.5 and body["max_tokens"] == 50


def test_openrouter_loguea_tokens(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="app.modules.llm.client")
    _openrouter(lambda r: httpx.Response(200, json=_completion("ok"))).generar("s", [])
    registro = next(r for r in caplog.records if hasattr(r, "latencia_ms"))
    assert registro.proveedor == "openrouter" and registro.modelo == "org/modelo"
    assert registro.tokens_entrada == 10 and registro.tokens_salida == 3
    assert isinstance(registro.latencia_ms, int)


@pytest.mark.parametrize("contenido", [None, "", "   "])
def test_openrouter_respuesta_vacia(contenido: str | None) -> None:
    cliente = _openrouter(lambda r: httpx.Response(200, json=_completion(contenido, usage=False)))
    with pytest.raises(LLMError, match="respuesta vacía"):
        cliente.generar("s", [])


def test_openrouter_sin_choices() -> None:
    cuerpo = {**_completion("x"), "choices": []}
    with pytest.raises(LLMError, match="respuesta vacía"):
        _openrouter(lambda r: httpx.Response(200, json=cuerpo)).generar("s", [])


def test_openrouter_error_http() -> None:
    cliente = _openrouter(lambda r: httpx.Response(401, json={"error": {"message": "No auth credentials found"}}))
    with pytest.raises(LLMError, match="OpenRouter respondió 401"):
        cliente.generar("s", [])


def test_openrouter_modelo_inexistente() -> None:
    cliente = _openrouter(lambda r: httpx.Response(404, json={"error": {"message": "model not found"}}))
    with pytest.raises(LLMError, match="404.*org/modelo"):
        cliente.generar("s", [])


def test_openrouter_error_conexion() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin red", request=req)

    with pytest.raises(LLMError, match="No se pudo conectar con OpenRouter"):
        _openrouter(handler).generar("s", [])


def test_openrouter_modelo_normal_sin_reasoning() -> None:
    recibido = {}

    def handler(req: httpx.Request) -> httpx.Response:
        recibido["body"] = json.loads(req.content)
        return httpx.Response(200, json=_completion("ok"))

    _openrouter(handler).generar("s", [], max_tokens=1024)
    assert "reasoning" not in recibido["body"]
    assert recibido["body"]["max_tokens"] == 1024


@pytest.mark.parametrize("modelo", ["openai/gpt-5-nano", "openai/gpt-5", "openai/o1", "o3-mini", "openai/o4-mini"])
def test_openrouter_modelo_razonamiento_envia_effort_y_sube_max_tokens(modelo: str) -> None:
    recibido = {}

    def handler(req: httpx.Request) -> httpx.Response:
        recibido["body"] = json.loads(req.content)
        return httpx.Response(200, json=_completion("ok"))

    _openrouter(handler, model=modelo).generar("s", [], max_tokens=1024)
    assert recibido["body"]["reasoning"] == {"effort": "low"}
    assert recibido["body"]["max_tokens"] == 2000


def test_openrouter_razonamiento_respeta_max_tokens_mayor() -> None:
    recibido = {}

    def handler(req: httpx.Request) -> httpx.Response:
        recibido["body"] = json.loads(req.content)
        return httpx.Response(200, json=_completion("ok"))

    _openrouter(handler, model="openai/gpt-5-nano").generar("s", [], max_tokens=4000)
    assert recibido["body"]["max_tokens"] == 4000


@pytest.mark.parametrize(
    ("modelo", "esperado"),
    [
        ("openai/gpt-5-nano", True),
        ("gpt-5", True),
        ("openai/gpt-5.1", True),
        ("openai/o1", True),
        ("openai/o3-mini", True),
        ("openai/gpt-4o-mini", False),
        ("qwen2.5:7b", False),
        ("meta-llama/llama-3.1-8b-instruct", False),
        ("openai/omni-moderation", False),
    ],
)
def test_es_modelo_razonamiento(modelo: str, esperado: bool) -> None:
    assert es_modelo_razonamiento(modelo) is esperado


def test_openrouter_detallado_devuelve_finish_reason_y_tokens() -> None:
    cuerpo = _completion("ok", finish_reason="stop")
    cuerpo["usage"]["completion_tokens_details"] = {"reasoning_tokens": 120}
    gen = _openrouter(lambda r: httpx.Response(200, json=cuerpo)).generar_detallado("s", [])
    assert gen == Generacion(
        texto="ok", finish_reason="stop", tokens_entrada=10, tokens_salida=3, tokens_razonamiento=120
    )


def test_openrouter_vacia_por_razonamiento_incluye_finish_reason() -> None:
    """Caso real de gpt-5-nano: todo el presupuesto se va en razonar y content llega vacío."""
    cuerpo = _completion("", finish_reason="length")
    cuerpo["usage"] = {
        "prompt_tokens": 900,
        "completion_tokens": 1024,
        "total_tokens": 1924,
        "completion_tokens_details": {"reasoning_tokens": 1024},
    }
    cliente = _openrouter(lambda r: httpx.Response(200, json=cuerpo), model="openai/gpt-5-nano")
    with pytest.raises(LLMError, match="respuesta vacía.*finish_reason=length.*razonamiento=1024"):
        cliente.generar("s", [])


def test_openrouter_loguea_respuesta_cruda_aunque_este_vacia(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="app.modules.llm.client")
    cliente = _openrouter(lambda r: httpx.Response(200, json=_completion("", finish_reason="length")))
    with pytest.raises(LLMError):
        cliente.generar("s", [])
    crudos = [r.getMessage() for r in caplog.records if "respuesta cruda" in r.getMessage()]
    assert len(crudos) == 1
    assert "finish_reason=length" in crudos[0] and "content=''" in crudos[0] and "prompt_tokens" in crudos[0]


def test_openrouter_configuracion_por_defecto() -> None:
    cliente = OpenRouterLLMClient(api_key="sk-test", model="m", base_url="http://openrouter.test/api/v1")
    sdk = cliente._client
    assert sdk.timeout == 60.0
    assert sdk.max_retries == 2
    assert sdk.default_headers["X-Title"] == "agente-arquitectura"
    assert str(sdk.base_url).startswith("http://openrouter.test/api/v1")


# ---------------------------------------------------------------- Ollama


def _ollama(handler) -> OllamaLLMClient:
    return OllamaLLMClient("http://ollama.test/", "qwen2.5", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_ollama_exito_payload() -> None:
    recibido = {}

    def handler(req: httpx.Request) -> httpx.Response:
        recibido["url"] = str(req.url)
        recibido["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": " hola "}, "prompt_eval_count": 7, "eval_count": 2},
        )

    out = _ollama(handler).generar("SYS", [{"role": "user", "content": "q"}], temperatura=0.1, max_tokens=64)

    assert out == "hola"
    assert recibido["url"] == "http://ollama.test/api/chat"
    assert recibido["body"] == {
        "model": "qwen2.5",
        "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "q"}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 64},
    }


def test_ollama_loguea_tokens(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="app.modules.llm.client")
    cuerpo = {"message": {"content": "ok"}, "prompt_eval_count": 7, "eval_count": 2}
    _ollama(lambda r: httpx.Response(200, json=cuerpo)).generar("s", [])
    registro = next(r for r in caplog.records if hasattr(r, "latencia_ms"))
    assert (registro.proveedor, registro.modelo) == ("ollama", "qwen2.5")
    assert (registro.tokens_entrada, registro.tokens_salida) == (7, 2)


@pytest.mark.parametrize("cuerpo", [{"message": {"content": ""}}, {"message": {}}, {}, {"message": {"content": "  "}}])
def test_ollama_respuesta_vacia(cuerpo: dict) -> None:
    with pytest.raises(LLMError, match="respuesta vacía"):
        _ollama(lambda r: httpx.Response(200, json=cuerpo)).generar("s", [])


def test_ollama_detallado_y_finish_reason_en_vacia() -> None:
    cuerpo = {"message": {"content": "ok"}, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2}
    gen = _ollama(lambda r: httpx.Response(200, json=cuerpo)).generar_detallado("s", [])
    assert (gen.texto, gen.finish_reason, gen.tokens_entrada, gen.tokens_salida) == ("ok", "stop", 7, 2)
    vacia = {"message": {"content": ""}, "done_reason": "length"}
    with pytest.raises(LLMError, match="respuesta vacía.*finish_reason=length"):
        _ollama(lambda r: httpx.Response(200, json=vacia)).generar("s", [])


def test_ollama_modelo_no_descargado() -> None:
    cliente = _ollama(lambda r: httpx.Response(404, json={"error": "model 'qwen2.5' not found"}))
    with pytest.raises(LLMError, match="ejecuta ollama pull qwen2.5"):
        cliente.generar("s", [])


def test_ollama_error_http() -> None:
    with pytest.raises(LLMError, match="Ollama respondió 500"):
        _ollama(lambda r: httpx.Response(500, text="boom")).generar("s", [])


def test_ollama_no_json() -> None:
    with pytest.raises(LLMError, match="no JSON"):
        _ollama(lambda r: httpx.Response(200, text="<html>")).generar("s", [])


def test_ollama_error_conexion() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("rechazada", request=req)

    with pytest.raises(LLMError, match="No se pudo conectar con Ollama"):
        _ollama(handler).generar("s", [])


# ---------------------------------------------------------------- fábrica y config


def test_fabrica_ollama() -> None:
    cliente = create_llm_client(_settings(ollama_url="http://o:1"), "m1")
    assert isinstance(cliente, OllamaLLMClient)
    assert cliente.modelo == "m1" and cliente._url == "http://o:1/api/chat"


def test_fabrica_openrouter() -> None:
    s = _settings(llm_provider="openrouter", openrouter_api_key="sk-x", openrouter_base_url="http://or.test/v1")
    cliente = create_llm_client(s, "org/m2")
    assert isinstance(cliente, OpenRouterLLMClient)
    assert cliente.modelo == "org/m2"
    assert cliente._client.api_key == "sk-x"
    assert str(cliente._client.base_url).startswith("http://or.test/v1")


def test_config_valida() -> None:
    assert _settings().llm_model_answer == "ans"
    assert _settings(llm_provider="openrouter", openrouter_api_key="sk").llm_provider == "openrouter"


@pytest.mark.parametrize(
    ("kw", "faltan"),
    [
        ({"llm_model_classifier": ""}, "LLM_MODEL_CLASSIFIER"),
        ({"llm_model_answer": "  "}, "LLM_MODEL_ANSWER"),
        ({"llm_model_classifier": "", "llm_model_answer": ""}, "LLM_MODEL_CLASSIFIER, LLM_MODEL_ANSWER"),
        ({"llm_provider": "openrouter", "openrouter_api_key": None}, "OPENROUTER_API_KEY"),
        ({"llm_provider": "openrouter", "openrouter_api_key": ""}, "OPENROUTER_API_KEY"),
    ],
)
def test_config_invalida(kw: dict, faltan: str) -> None:
    with pytest.raises(ValidationError, match=f"define {faltan} en .env"):
        _settings(**kw)


def test_config_ollama_no_exige_api_key() -> None:
    assert _settings(llm_provider="ollama", openrouter_api_key=None).openrouter_api_key is None


# ---------------------------------------------------------------- prompts y citas


def test_system_prompt_reglas() -> None:
    assert "SOLO" in SYSTEM_PROMPT_RAG
    assert NO_ENCONTRADO in SYSTEM_PROMPT_RAG
    assert "[patrones.pdf, p. 12]" in SYSTEM_PROMPT_RAG
    assert "Telegram" in SYSTEM_PROMPT_RAG


def test_system_prompt_traduce_y_no_exige_mismas_palabras() -> None:
    assert "inglés" in SYSTEM_PROMPT_RAG and "tradúcelos" in SYSTEM_PROMPT_RAG
    assert "otras palabras" in SYSTEM_PROMPT_RAG
    assert f'"{NO_ENCONTRADO}" solo si ningún fragmento trata el tema' in SYSTEM_PROMPT_RAG


def test_build_rag_mensajes_numera() -> None:
    mensajes = build_rag_mensajes("¿Qué es CQRS?", [frag("a.pdf", "p. 3", "uno"), frag("adr.md", "§ Decisión", "dos")])
    assert len(mensajes) == 1 and mensajes[0]["role"] == "user"
    contenido = mensajes[0]["content"]
    assert "[1] documento: a.pdf | ubicación: p. 3\nuno" in contenido
    assert "[2] documento: adr.md | ubicación: § Decisión\ndos" in contenido
    assert contenido.endswith("Pregunta: ¿Qué es CQRS?")


def test_extraer_citas() -> None:
    texto = "CQRS separa lecturas [a.pdf, p. 3]. Ver también [b.pdf, p. 10; adr.md, § Decisión] y [1]."
    assert extraer_citas(texto) == [("a.pdf", "p. 3"), ("b.pdf", "p. 10"), ("adr.md", "§ Decisión")]


def test_fuentes_solo_las_citadas_y_sin_duplicados() -> None:
    fragmentos = [frag("a.pdf", "p. 3"), frag("b.pdf", "p. 10"), frag("c.pdf", "p. 1"), frag("adr.md", "p. 2 · § Intro")]
    texto = "X [a.pdf, p. 3]. Y [A.PDF,  p. 3]. Z [adr.md, § Intro]. W [inventado.pdf, p. 9]."
    fuentes = fuentes_citadas(texto, fragmentos)
    assert [(f.documento, f.seccion_pagina) for f in fuentes] == [("a.pdf", "p. 3"), ("adr.md", "p. 2 · § Intro")]


# ---------------------------------------------------------------- AnswerService


class FakeLLM(LLMClient):
    proveedor = "fake"
    modelo = "fake-model"

    def __init__(self, respuesta: str) -> None:
        self.respuesta = respuesta
        self.llamadas: list[tuple[str, list[dict[str, str]]]] = []

    def generar(self, system, mensajes, temperatura=0.2, max_tokens=1024) -> str:
        self.llamadas.append((system, mensajes))
        return self.respuesta


class FakeLLMDetallado(FakeLLM):
    def generar_detallado(self, system, mensajes, temperatura=0.2, max_tokens=1024) -> Generacion:
        return Generacion(
            texto=self.generar(system, mensajes), finish_reason="stop", tokens_entrada=50, tokens_salida=8,
            tokens_razonamiento=64,
        )


class LLMVacio(FakeLLM):
    def generar(self, *a, **kw) -> str:
        raise LLMError("OpenRouter devolvió una respuesta vacía (modelo 'x'), finish_reason=length.")


def test_answer_respuesta_vacia_no_se_convierte_en_no_encontrado() -> None:
    with pytest.raises(LLMError, match="finish_reason=length"):
        AnswerService(LLMVacio("")).responder_con_contexto("x", [frag("a.pdf", "p. 1")])


def test_answer_propaga_info_generacion() -> None:
    resultado = AnswerService(FakeLLMDetallado("ok [a.pdf, p. 1].")).responder_con_contexto("x", [frag("a.pdf", "p. 1")])
    assert resultado.generacion.finish_reason == "stop"
    assert (resultado.generacion.tokens_entrada, resultado.generacion.tokens_salida) == (50, 8)


def test_answer_sin_fragmentos_no_llama_al_llm() -> None:
    llm = FakeLLM("no debería usarse")
    resultado = AnswerService(llm).responder_con_contexto("¿algo?", [])
    assert resultado.respuesta == NO_ENCONTRADO
    assert resultado.fuentes == []
    assert llm.llamadas == []


def test_answer_con_fragmentos() -> None:
    llm = FakeLLM("CQRS separa comandos y consultas [a.pdf, p. 3].")
    fragmentos = [frag("a.pdf", "p. 3"), frag("b.pdf", "p. 4")]
    resultado = AnswerService(llm).responder_con_contexto("¿CQRS?", fragmentos)
    assert resultado.respuesta.startswith("CQRS")
    assert [f.documento for f in resultado.fuentes] == ["a.pdf"]
    system, mensajes = llm.llamadas[0]
    assert system == SYSTEM_PROMPT_RAG
    assert "b.pdf" in mensajes[0]["content"]


def test_answer_no_encontrado_sin_fuentes() -> None:
    resultado = AnswerService(FakeLLM(NO_ENCONTRADO)).responder_con_contexto("x", [frag("a.pdf", "p. 1")])
    assert resultado.respuesta == NO_ENCONTRADO and resultado.fuentes == []


# ---------------------------------------------------------------- router /llm/ask


class FakeRetriever:
    def __init__(self, fragmentos=None, error: Exception | None = None) -> None:
        self.fragmentos = fragmentos or []
        self.error = error
        self.llamadas: list[tuple[str, int | None]] = []

    def search(self, q: str, k: int | None = None) -> list[Fragmento]:
        self.llamadas.append((q, k))
        if self.error:
            raise self.error
        return self.fragmentos


@pytest.fixture
def cliente_api():
    def _montar(retriever: FakeRetriever, llm: LLMClient) -> TestClient:
        app.dependency_overrides[get_retriever] = lambda: retriever
        app.dependency_overrides[get_answer_service] = lambda: AnswerService(llm)
        return TestClient(app)

    yield _montar
    app.dependency_overrides.clear()


def test_ask_ok(cliente_api) -> None:
    retriever = FakeRetriever([frag("a.pdf", "p. 3", "CQRS...")])
    resp = cliente_api(retriever, FakeLLM("Es un patrón [a.pdf, p. 3].")).post("/llm/ask", json={"pregunta": "¿CQRS?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["respuesta"] == "Es un patrón [a.pdf, p. 3]."
    assert body["fuentes"] == [{"documento": "a.pdf", "seccion_pagina": "p. 3"}]
    assert body["fragmentos"][0]["documento"] == "a.pdf"
    assert body["modelo"] == "fake-model"
    assert isinstance(body["latencia_ms"], int)
    assert retriever.llamadas == [("¿CQRS?", 4)]


def test_ask_sin_debug_no_incluye_metadatos(cliente_api) -> None:
    resp = cliente_api(FakeRetriever([frag("a.pdf", "p. 3")]), FakeLLMDetallado("x")).post(
        "/llm/ask", json={"pregunta": "q"}
    )
    body = resp.json()
    assert body["debug"] is None
    assert "generacion" not in body


def test_ask_debug_incluye_finish_reason_y_tokens(cliente_api) -> None:
    resp = cliente_api(FakeRetriever([frag("a.pdf", "p. 3")]), FakeLLMDetallado("x")).post(
        "/llm/ask?debug=true", json={"pregunta": "q"}
    )
    assert resp.status_code == 200
    assert resp.json()["debug"] == {
        "finish_reason": "stop",
        "tokens_entrada": 50,
        "tokens_salida": 8,
        "tokens_razonamiento": 64,
    }


def test_ask_debug_sin_llamada_al_llm(cliente_api) -> None:
    resp = cliente_api(FakeRetriever([]), FakeLLMDetallado("x")).post("/llm/ask?debug=true", json={"pregunta": "q"})
    body = resp.json()
    assert body["respuesta"] == NO_ENCONTRADO
    assert body["debug"] == {"finish_reason": None, "tokens_entrada": None, "tokens_salida": None, "tokens_razonamiento": None}


def test_ask_respuesta_vacia_es_502_no_no_encontrado(cliente_api) -> None:
    resp = cliente_api(FakeRetriever([frag("a.pdf", "p. 1")]), LLMVacio("")).post("/llm/ask", json={"pregunta": "q"})
    assert resp.status_code == 502
    assert "finish_reason=length" in resp.json()["detail"]


def test_ask_coleccion_no_existe(cliente_api) -> None:
    resp = cliente_api(FakeRetriever(error=ColeccionNoExiste("falta ingesta")), FakeLLM("x")).post(
        "/llm/ask", json={"pregunta": "q"}
    )
    assert resp.status_code == 404


def test_ask_error_llm(cliente_api) -> None:
    class LLMRoto(FakeLLM):
        def generar(self, *a, **kw) -> str:
            raise LLMError("ejecuta ollama pull x")

    resp = cliente_api(FakeRetriever([frag("a.pdf", "p. 1")]), LLMRoto("")).post("/llm/ask", json={"pregunta": "q"})
    assert resp.status_code == 502
    assert "ollama pull" in resp.json()["detail"]


@pytest.mark.parametrize("body", [{"pregunta": ""}, {"pregunta": "q", "k": 0}, {"pregunta": "q", "k": 21}])
def test_ask_validacion(cliente_api, body: dict) -> None:
    assert cliente_api(FakeRetriever(), FakeLLM("x")).post("/llm/ask", json=body).status_code == 422


# ---------------------------------------------------------------- health LLM


def _check(settings: Settings, handler) -> tuple[bool, list[str]]:
    urls: list[str] = []

    def registrar(req: httpx.Request) -> httpx.Response:
        urls.append(str(req.url))
        return handler(req)

    async def correr() -> bool:
        async with httpx.AsyncClient(transport=httpx.MockTransport(registrar)) as client:
            return await check_llm(client, settings)

    return asyncio.run(correr()), urls


def test_health_llm_openrouter() -> None:
    s = _settings(llm_provider="openrouter", openrouter_api_key="sk", openrouter_base_url="http://or.test/v1")
    ok, urls = _check(s, lambda r: httpx.Response(200, json={"data": []}))
    assert ok and urls == ["http://or.test/v1/models"]
    assert _check(s, lambda r: httpx.Response(503))[0] is False


@pytest.mark.parametrize(
    ("modelo", "disponibles", "esperado"),
    [
        ("qwen2.5", ["bge-m3:latest", "qwen2.5:latest"], True),
        ("qwen2.5:7b", ["qwen2.5:7b"], True),
        ("qwen2.5:7b", ["qwen2.5:latest"], False),
        ("llama3", ["bge-m3:latest"], False),
    ],
)
def test_health_llm_ollama(modelo: str, disponibles: list[str], esperado: bool) -> None:
    s = _settings(llm_model_answer=modelo, ollama_url="http://o.test")
    tags = {"models": [{"name": n} for n in disponibles]}
    ok, urls = _check(s, lambda r: httpx.Response(200, json=tags))
    assert ok is esperado and urls == ["http://o.test/api/tags"]


def test_health_llm_sin_conexion() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("x", request=req)

    assert _check(_settings(), handler)[0] is False
