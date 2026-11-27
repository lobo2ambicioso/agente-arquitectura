"""Formateo de ChatResponse a mensajes de Telegram (parse_mode=HTML)."""

import html

from app.modules.agent.schemas import Accion
from app.modules.chat.schemas import ChatResponse
from app.modules.llm.schemas import Fuente

LIMITE_TELEGRAM = 4096
"""Longitud máxima de un mensaje de texto en Telegram."""

LIMITE_TROZO = 4000
"""Margen bajo el límite real para el texto ya escapado."""


def formatear_fuentes(fuentes: list[Fuente]) -> str:
    """Bloque "📚 Fuentes:" con "• documento, ubicación", sin duplicados. Vacío si no hay fuentes."""
    vistas: set[tuple[str, str]] = set()
    lineas = []
    for f in fuentes:
        clave = (f.documento, f.seccion_pagina)
        if clave in vistas:
            continue
        vistas.add(clave)
        lineas.append(f"• {html.escape(f.documento)}, {html.escape(f.seccion_pagina)}")
    return "📚 Fuentes:\n" + "\n".join(lineas) if lineas else ""


def formatear_respuesta(respuesta: ChatResponse) -> str:
    """Respuesta escapada + fuentes + línea final con el id corto de la traza (HTML)."""
    partes = [html.escape(respuesta.respuesta.strip())]
    if respuesta.accion == Accion.TOOL:
        partes.append("🧮 Fuente: herramienta de disponibilidad")
    elif bloque := formatear_fuentes(respuesta.fuentes):
        partes.append(bloque)
    partes.append(f"<i>id: {html.escape(respuesta.traza_id[:8])}</i>")
    return "\n\n".join(partes)


def _corte_seguro(texto: str, limite: int) -> int:
    """Posición de corte <= limite que no parte una entidad HTML (&amp;, &lt;...)."""
    amp = texto.rfind("&", max(0, limite - 10), limite)
    if amp != -1 and ";" not in texto[amp:limite]:
        return amp
    return limite


def dividir_mensaje(texto: str, limite: int = LIMITE_TROZO) -> list[str]:
    """Trozos <= limite. Corta preferentemente en párrafo, después en línea, después en espacio."""
    trozos: list[str] = []
    resto = texto
    while len(resto) > limite:
        ventana = resto[:limite]
        corte = next(
            (pos for sep in ("\n\n", "\n", " ") if (pos := ventana.rfind(sep)) > limite // 2),
            _corte_seguro(resto, limite),
        )
        trozos.append(resto[:corte].rstrip())
        resto = resto[corte:].lstrip()
    if resto.strip():
        trozos.append(resto)
    return trozos
