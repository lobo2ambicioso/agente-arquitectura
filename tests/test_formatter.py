"""Formatter de Telegram: fuentes, escape HTML y división de mensajes."""

from app.modules.agent.schemas import Accion
from app.modules.chat.schemas import FUENTE_HERRAMIENTA, ChatResponse
from app.modules.llm.schemas import Fuente
from app.modules.telegram.formatter import LIMITE_TELEGRAM, dividir_mensaje, formatear_fuentes, formatear_respuesta

ID = "0123456789abcdef0123456789abcdef"


def resp(texto: str = "Hola", fuentes: list[Fuente] | None = None, accion: Accion = Accion.RAG) -> ChatResponse:
    return ChatResponse(respuesta=texto, fuentes=fuentes or [], accion=accion, traza_id=ID)


def test_fuentes_sin_duplicados() -> None:
    fuentes = [
        Fuente(documento="articulo_3.pdf", seccion_pagina="p. 4"),
        Fuente(documento="articulo_3.pdf", seccion_pagina="p. 4"),
        Fuente(documento="adr-001.md", seccion_pagina="§ Decisión"),
    ]
    assert formatear_fuentes(fuentes) == "📚 Fuentes:\n• articulo_3.pdf, p. 4\n• adr-001.md, § Decisión"
    assert formatear_fuentes([]) == ""


def test_respuesta_rag_con_fuentes_e_id() -> None:
    out = formatear_respuesta(resp("Texto [articulo_3.pdf, p. 4].", [Fuente(documento="articulo_3.pdf", seccion_pagina="p. 4")]))
    assert out == "Texto [articulo_3.pdf, p. 4].\n\n📚 Fuentes:\n• articulo_3.pdf, p. 4\n\n<i>id: 01234567</i>"


def test_respuesta_tool() -> None:
    out = formatear_respuesta(resp("99.95%", [FUENTE_HERRAMIENTA], accion=Accion.TOOL))
    assert "🧮 Fuente: herramienta de disponibilidad" in out
    assert "📚" not in out


def test_respuesta_sin_fuentes() -> None:
    out = formatear_respuesta(resp("👋 Hola", accion=Accion.DIRECTO))
    assert out == "👋 Hola\n\n<i>id: 01234567</i>"


def test_escapa_html() -> None:
    out = formatear_respuesta(
        resp("A < B & C > D <script>", [Fuente(documento="a&b<x>.pdf", seccion_pagina="p. 1")])
    )
    assert "A &lt; B &amp; C &gt; D &lt;script&gt;" in out
    assert "• a&amp;b&lt;x&gt;.pdf, p. 1" in out
    assert "<script>" not in out


def test_no_divide_mensajes_cortos() -> None:
    assert dividir_mensaje("hola") == ["hola"]


def test_divide_por_parrafos() -> None:
    parrafos = [f"Párrafo {i}. " + "x" * 900 for i in range(10)]
    trozos = dividir_mensaje("\n\n".join(parrafos))
    assert len(trozos) > 1
    assert all(len(t) <= 4000 for t in trozos)
    assert all(t.startswith("Párrafo") for t in trozos)  # no corta a mitad de párrafo
    assert "\n\n".join(trozos) == "\n\n".join(parrafos)


def test_divide_texto_sin_separadores() -> None:
    texto = "a" * 9000
    trozos = dividir_mensaje(texto)
    assert [len(t) for t in trozos] == [4000, 4000, 1000]
    assert "".join(trozos) == texto


def test_divide_sin_partir_entidades_html() -> None:
    texto = "a" * 3998 + "&amp;" + "b" * 100
    trozos = dividir_mensaje(texto)
    assert trozos[0] == "a" * 3998 and trozos[1].startswith("&amp;")


def test_respuesta_larga_formateada_cabe_en_telegram() -> None:
    larga = formatear_respuesta(resp("<>&" * 3000))  # crece al escapar
    assert all(len(t) <= LIMITE_TELEGRAM for t in dividir_mensaje(larga))
