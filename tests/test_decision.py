"""Reglas de decisión R1..R5 (funciones puras, sin LLM)."""

import pytest

from app.modules.agent.decision import AVISO_NO_CORPUS, decidir, supera_umbral
from app.modules.agent.schemas import Accion, Clasificacion, TipoPregunta
from app.modules.rag.schemas import Fragmento


def clf(tipo: TipoPregunta, confianza: float = 0.9, origen: str = "llm") -> Clasificacion:
    return Clasificacion(tipo=tipo, confianza=confianza, razon="test", origen=origen)


def test_calculo_va_a_tool() -> None:
    d = decidir(clf(TipoPregunta.CALCULO, origen="reglas"), hay_fragmentos_relevantes=False)
    assert (d.accion, d.regla) == (Accion.TOOL, "R1")


def test_calculo_va_a_tool_aunque_haya_fragmentos_y_poca_confianza() -> None:
    # R1 se evalúa antes que R3 y R4.
    d = decidir(clf(TipoPregunta.CALCULO, confianza=0.2), hay_fragmentos_relevantes=True)
    assert (d.accion, d.regla) == (Accion.TOOL, "R1")


def test_directo_va_a_directo() -> None:
    d = decidir(clf(TipoPregunta.DIRECTO, origen="reglas"), hay_fragmentos_relevantes=True)
    assert (d.accion, d.regla) == (Accion.DIRECTO, "R2")


@pytest.mark.parametrize("tipo", [TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF])
def test_baja_confianza_pide_aclarar(tipo: TipoPregunta) -> None:
    d = decidir(clf(tipo, confianza=0.49), hay_fragmentos_relevantes=True)
    assert (d.accion, d.regla) == (Accion.ACLARAR, "R3")


def test_fallback_del_clasificador_pide_aclarar() -> None:
    # El clasificador devuelve CONCEPTUAL 0.3 cuando el LLM falla dos veces.
    d = decidir(clf(TipoPregunta.CONCEPTUAL, confianza=0.3, origen="reglas"), hay_fragmentos_relevantes=True)
    assert d.regla == "R3"


@pytest.mark.parametrize("tipo", [TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF])
def test_conceptual_va_a_rag(tipo: TipoPregunta) -> None:
    d = decidir(clf(tipo, confianza=0.5), hay_fragmentos_relevantes=True)  # 0.5 no es < 0.5
    assert (d.accion, d.regla) == (Accion.RAG, "R4")


@pytest.mark.parametrize("tipo", [TipoPregunta.CONCEPTUAL, TipoPregunta.PATRON, TipoPregunta.TRADEOFF])
def test_sin_fragmentos_relevantes_va_a_directo_con_aviso(tipo: TipoPregunta) -> None:
    d = decidir(clf(tipo), hay_fragmentos_relevantes=False)
    assert (d.accion, d.regla) == (Accion.DIRECTO, "R5")
    assert AVISO_NO_CORPUS in d.motivo


def test_supera_umbral() -> None:
    def f(score: float) -> Fragmento:
        return Fragmento(documento="a.pdf", seccion_pagina="p. 1", texto="t", score=score)

    assert supera_umbral([f(0.39), f(0.40)], 0.40) is True
    assert supera_umbral([f(0.39)], 0.40) is False
    assert supera_umbral([], 0.40) is False
