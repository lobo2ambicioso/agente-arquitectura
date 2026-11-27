"""Tests de la herramienta de disponibilidad compuesta."""

import copy
import json
import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.tools import TOOLS
from app.modules.tools.availability import (
    calcular_disponibilidad,
    disponibilidad_k_de_n,
    disponibilidad_mtbf_mttr,
    disponibilidad_paralelo,
    disponibilidad_serie,
    formatear_porcentaje,
)
from app.modules.tools.router import EJEMPLOS
from app.modules.tools.schemas import AvailabilityRequest

client = TestClient(app)
URL = "/tools/availability"


def comp(nombre: str, a: float) -> dict:
    return {"tipo": "componente", "nombre": nombre, "disponibilidad": a}


def serie(nombre: str, *elementos: dict) -> dict:
    return {"tipo": "serie", "nombre": nombre, "elementos": list(elementos)}


def paralelo(nombre: str, *elementos: dict) -> dict:
    return {"tipo": "paralelo", "nombre": nombre, "elementos": list(elementos)}


def post(topologia: dict, **extra) -> dict:
    resp = client.post(URL, json={"topologia": topologia, **extra})
    assert resp.status_code == 200, resp.text
    return resp.json()


MIXTO = serie("sistema", comp("lb", 0.9999), paralelo("apps", comp("app-1", 0.99), comp("app-2", 0.99)), comp("bd", 0.999))


# ---------------------------------------------------------------- fórmulas


def test_serie() -> None:
    assert disponibilidad_serie([0.99, 0.99]) == pytest.approx(0.9801)
    assert post(serie("s", comp("a", 0.99), comp("b", 0.99)))["disponibilidad"] == 0.9801


def test_paralelo() -> None:
    assert disponibilidad_paralelo([0.9, 0.9]) == pytest.approx(0.99)
    assert post(paralelo("p", comp("a", 0.9), comp("b", 0.9)))["disponibilidad"] == 0.99


def test_k_de_n() -> None:
    assert disponibilidad_k_de_n(2, 3, 0.9) == pytest.approx(0.972)
    r = post({"tipo": "k_de_n", "nombre": "cluster", "k": 2, "n": 3, "disponibilidad": 0.9})
    assert r["disponibilidad"] == 0.972
    assert r["puntos_unicos_falla"] == []


def test_k_de_n_casos_extremos() -> None:
    assert disponibilidad_k_de_n(1, 3, 0.9) == pytest.approx(disponibilidad_paralelo([0.9] * 3))
    assert disponibilidad_k_de_n(3, 3, 0.9) == pytest.approx(disponibilidad_serie([0.9] * 3))


def test_mtbf_mttr() -> None:
    assert disponibilidad_mtbf_mttr(1000, 1) == pytest.approx(0.999001, abs=1e-6)
    r = post({"tipo": "componente", "nombre": "srv", "mtbf": 1000, "mttr": 1})
    assert r["disponibilidad"] == pytest.approx(0.999001, abs=1e-6)


def test_arbol_mixto_valor_exacto() -> None:
    esperado = 0.9999 * (1 - (1 - 0.99) ** 2) * 0.999  # = 0.9999 · 0.9999 · 0.999 = 0.99880020999
    r = post(MIXTO)
    assert r["disponibilidad"] == round(esperado, 6) == 0.9988
    assert r["porcentaje"] == "99.88%"
    assert r["nueves"] == pytest.approx(-math.log10(1 - esperado), abs=1e-4)
    assert r["downtime_anual_horas"] == pytest.approx((1 - esperado) * 8760, abs=1e-4)
    assert r["downtime_mensual_minutos"] == pytest.approx((1 - esperado) * 8760 / 12 * 60, abs=1e-4)
    assert [(d["nombre"], d["tipo"]) for d in r["desglose"]] == [
        ("lb", "componente"),
        ("app-1", "componente"),
        ("app-2", "componente"),
        ("apps", "paralelo"),
        ("bd", "componente"),
        ("sistema", "serie"),
    ]
    assert next(d for d in r["desglose"] if d["nombre"] == "apps")["disponibilidad"] == 0.9999
    assert r["advertencias"] == []


def test_puntos_unicos_falla() -> None:
    assert post(MIXTO)["puntos_unicos_falla"] == ["lb", "bd"]
    anidado = serie("raiz", comp("dns", 0.9999), serie("interna", comp("cache", 0.999), paralelo("p", comp("x", 0.9), comp("y", 0.9))))
    assert post(anidado)["puntos_unicos_falla"] == ["dns", "cache"]


def test_horas_periodo_personalizado() -> None:
    r = post(comp("a", 0.99), horas_periodo=720)
    assert r["downtime_anual_horas"] == pytest.approx(7.2)
    assert r["downtime_mensual_minutos"] == pytest.approx(7.2 / 12 * 60)


def test_disponibilidad_uno_genera_advertencia() -> None:
    r = post(serie("s", comp("perfecto", 1.0), comp("b", 0.99)))
    assert r["disponibilidad"] == 0.99
    assert any("perfecto" in a and "nunca falla" in a for a in r["advertencias"])

    total = post(comp("ideal", 1.0))
    assert total["nueves"] == "infinito"
    assert total["downtime_anual_horas"] == 0
    assert total["porcentaje"] == "100.00%"


def test_k_igual_n_advierte() -> None:
    r = post({"tipo": "k_de_n", "nombre": "q", "k": 3, "n": 3, "disponibilidad": 0.9})
    assert any("no hay redundancia" in a for a in r["advertencias"])


def test_formatear_porcentaje() -> None:
    assert formatear_porcentaje(0.9995) == "99.95%"
    assert formatear_porcentaje(0.99) == "99.00%"
    assert formatear_porcentaje(0.999001) == "99.9001%"
    assert formatear_porcentaje(0.99999999) == "99.999999%"


def test_registro_tools() -> None:
    tool = TOOLS["disponibilidad"]
    assert tool["schema"] is AvailabilityRequest and tool["descripcion"]
    r = tool["funcion"](AvailabilityRequest.model_validate({"topologia": MIXTO}))
    assert r == calcular_disponibilidad(AvailabilityRequest.model_validate({"topologia": MIXTO}))


def test_ejemplos_openapi_son_validos() -> None:
    for nombre, ejemplo in EJEMPLOS.items():
        resp = client.post(URL, json=ejemplo["value"])
        assert resp.status_code == 200, (nombre, resp.text)
    examples = client.get("/openapi.json").json()["paths"][URL]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert set(examples) == {"serie_3_servicios", "arbol_mixto", "k_de_n_2_de_3"}


# ---------------------------------------------------------------- inválidos -> 422


def _profundo(niveles: int) -> dict:
    nodo = comp("hoja", 0.99)
    for i in range(niveles - 1):
        nodo = serie(f"s{i}", nodo)
    return nodo


INVALIDOS = {
    "disponibilidad_cero": (comp("a", 0), "intervalo (0, 1]"),
    "disponibilidad_mayor_1": (comp("a", 1.5), "intervalo (0, 1]"),
    "disponibilidad_negativa": (comp("a", -0.1), "intervalo (0, 1]"),
    "disponibilidad_nan": (comp("a", float("nan")), "número finito"),
    "disponibilidad_infinita": (comp("a", float("inf")), "número finito"),
    "mtbf_cero": ({"tipo": "componente", "nombre": "a", "mtbf": 0, "mttr": 1}, "mtbf debe ser"),
    "mttr_negativo": ({"tipo": "componente", "nombre": "a", "mtbf": 100, "mttr": -1}, "mttr debe ser"),
    "ambas_formas": ({"tipo": "componente", "nombre": "a", "disponibilidad": 0.9, "mtbf": 100, "mttr": 1}, "no ambas formas"),
    "sin_forma": ({"tipo": "componente", "nombre": "a"}, "falta 'disponibilidad'"),
    "solo_mtbf": ({"tipo": "componente", "nombre": "a", "mtbf": 100}, "falta 'disponibilidad'"),
    "serie_vacia": (serie("s"), "al menos 1 elemento"),
    "paralelo_un_elemento": (paralelo("p", comp("a", 0.9)), "al menos 2 elementos"),
    "k_mayor_que_n": ({"tipo": "k_de_n", "nombre": "q", "k": 4, "n": 3, "disponibilidad": 0.9}, "no puede ser mayor que n"),
    "k_cero": ({"tipo": "k_de_n", "nombre": "q", "k": 0, "n": 3, "disponibilidad": 0.9}, "k debe ser al menos 1"),
    "k_de_n_disponibilidad_invalida": ({"tipo": "k_de_n", "nombre": "q", "k": 1, "n": 2, "disponibilidad": 2}, "intervalo (0, 1]"),
    "nombres_duplicados": (serie("s", comp("a", 0.9), paralelo("p", comp("a", 0.9), comp("b", 0.9))), "Nombres duplicados en la topología: a"),
    "profundidad_11": (_profundo(11), "profundidad 11"),
    "mas_de_100_componentes": (serie("s", *(comp(f"c{i}", 0.999) for i in range(101))), "101 componentes"),
    "k_de_n_cuenta_replicas": ({"tipo": "k_de_n", "nombre": "q", "k": 1, "n": 101, "disponibilidad": 0.9}, "101 componentes"),
}


@pytest.mark.parametrize("caso", list(INVALIDOS))
def test_invalidos_devuelven_422(caso: str) -> None:
    topologia, mensaje = INVALIDOS[caso]
    # json.dumps permite NaN/Infinity, igual que un cliente que los envíe literalmente
    resp = client.post(URL, content=json.dumps({"topologia": topologia}), headers={"Content-Type": "application/json"})
    assert resp.status_code == 422, resp.text
    mensajes = " | ".join(e["msg"] for e in resp.json()["detail"])
    assert mensaje in mensajes, mensajes
    assert "Value error" not in mensajes


def test_limites_validos_pasan() -> None:
    assert post(_profundo(10))["disponibilidad"] == 0.99
    assert post(serie("s", *(comp(f"c{i}", 0.999) for i in range(100))))["disponibilidad"] == round(0.999**100, 6)


def test_horas_periodo_invalido() -> None:
    resp = client.post(URL, json={"topologia": comp("a", 0.9), "horas_periodo": 0})
    assert resp.status_code == 422
    assert "horas_periodo debe ser" in resp.json()["detail"][0]["msg"]


def test_funciones_puras_validan() -> None:
    with pytest.raises(ValueError):
        disponibilidad_serie([])
    with pytest.raises(ValueError):
        disponibilidad_paralelo([0.9])
    with pytest.raises(ValueError):
        disponibilidad_k_de_n(4, 3, 0.9)
    with pytest.raises(ValueError):
        disponibilidad_mtbf_mttr(0, 1)
    with pytest.raises(ValueError):
        disponibilidad_serie([1.2])


def test_no_muta_entrada() -> None:
    original = copy.deepcopy(MIXTO)
    post(MIXTO)
    assert MIXTO == original
