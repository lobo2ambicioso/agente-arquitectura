"""Textos fijos del chat y prompt de redacción del resultado de la herramienta."""

from app.modules.agent.schemas import TipoPregunta
from app.modules.llm.prompts import NO_ENCONTRADO

EJEMPLO_TOPOLOGIA = "2 servidores de 99.9% en paralelo y una BD de 99.95% en serie"

EJEMPLOS: dict[TipoPregunta, list[str]] = {
    TipoPregunta.CONCEPTUAL: ["¿Qué es el ocultamiento de información?", "¿Qué es ATAM?"],
    TipoPregunta.PATRON: ["¿Cuándo conviene usar una arquitectura en capas?", "¿Qué problema resuelve CQRS?"],
    TipoPregunta.TRADEOFF: [
        "¿Monolito o microservicios para un equipo de 3 personas?",
        "¿Priorizo disponibilidad o consistencia en un carrito de compra?",
    ],
    TipoPregunta.CALCULO: [
        f"Tengo {EJEMPLO_TOPOLOGIA}, ¿qué disponibilidad tengo?",
        "Un clúster de 5 nodos de 99% que necesita 3 activos, ¿qué disponibilidad tiene?",
    ],
}

NOMBRES_TIPO = {
    TipoPregunta.CONCEPTUAL: "Conceptos",
    TipoPregunta.PATRON: "Patrones y estilos",
    TipoPregunta.TRADEOFF: "Comparar alternativas",
    TipoPregunta.CALCULO: "Cálculo de disponibilidad",
}

MENSAJE_PRESENTACION = f"""👋 Hola, soy un asistente de Arquitectura de Software.

Puedo:
• Explicar conceptos y patrones citando el corpus (artículos y ADRs).
• Comparar alternativas (trade-offs) según el corpus.
• Calcular la disponibilidad de una topología (serie, paralelo, k de n, MTBF/MTTR).

Prueba con:
• {EJEMPLOS[TipoPregunta.CONCEPTUAL][0]}
• {EJEMPLOS[TipoPregunta.TRADEOFF][0]}
• {EJEMPLOS[TipoPregunta.CALCULO][0]}

/help muestra más ejemplos · /reset borra la memoria de la conversación."""

MENSAJE_HELP = "Tipos de pregunta que entiendo:\n\n" + "\n\n".join(
    f"{NOMBRES_TIPO[tipo]}:\n" + "\n".join(f"• {e}" for e in ejemplos) for tipo, ejemplos in EJEMPLOS.items()
) + "\n\n/reset borra la memoria de la conversación (recuerdo las últimas 3 preguntas)."

MENSAJE_RESET = "🧹 Listo, olvidé la conversación anterior."

MENSAJE_NO_CORPUS = (
    f"{NO_ENCONTRADO}. Prueba a reformular la pregunta con otros términos "
    "(por ejemplo, el nombre del patrón o concepto en inglés) o pregunta por otro tema de arquitectura."
)

MENSAJE_ACLARAR_TOPOLOGIA = (
    "🧮 Entiendo que quieres calcular una disponibilidad, pero no pude identificar la topología. "
    "Indica cada componente con su disponibilidad y cómo se conectan, por ejemplo:\n"
    f"«{EJEMPLO_TOPOLOGIA}»"
)

MENSAJE_ERROR = "😕 Tuve un problema técnico al procesar tu pregunta. Inténtalo de nuevo en unos segundos."


def mensaje_aclarar(tipo: TipoPregunta) -> str:
    """Pide reformular con ejemplos del tipo que el clasificador intuyó (o de varios si no aplica)."""
    ejemplos = EJEMPLOS.get(tipo) or [e[0] for e in EJEMPLOS.values()]
    return (
        "🤔 No estoy seguro de haber entendido tu pregunta. Respondo sobre arquitectura de software; "
        "¿puedes reformularla con más detalle? Por ejemplo:\n"
    ) + "\n".join(
        f"• {e}" for e in ejemplos
    )


SYSTEM_PROMPT_HERRAMIENTA = """Explicas en español el resultado de una herramienta que calcula la disponibilidad de un sistema.

Reglas obligatorias:
1. Usa SOLO los números del JSON "resultado", copiados tal cual. No calcules, no redondees de otra forma y no inventes cifras.
2. Explica: la disponibilidad (campo "porcentaje"), los nueves ("nueves"), el downtime anual en horas ("downtime_anual_horas") y mensual en minutos ("downtime_mensual_minutos"), y los puntos únicos de falla ("puntos_unicos_falla"; si la lista está vacía, di que no hay). Menciona las "advertencias" si existen.
3. Puedes usar "desglose" para explicar qué bloque limita la disponibilidad, con sus mismos valores.
4. Breve y directo (es para Telegram): como máximo 2 párrafos cortos o una lista corta. Sin títulos ni tablas."""
