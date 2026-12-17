"""Etapa final: síntesis de un diagnóstico aprobado, o cierre sin diagnóstico validado.

Síntesis: el modelo decide qué priorizar (salida estructurada `Sintesis`: qué hechos, qué hipótesis y qué pasos van
primero), pero no escribe texto nuevo. La respuesta se compone solo con contenido que el validador ya aprobó: hechos
literales, la hipótesis rotulada como no confirmada y pasos citados. Así ninguna afirmación nueva del modelo llega al
usuario sin control. Después, un control final (defensa en profundidad) vuelve a revisar el texto armado.

Cierre: mensaje determinista que dice por qué no hay diagnóstico validado y qué falta, según la causa del cierre. No
incluye hipótesis, pasos ni texto libre del modelo.
"""

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import BaseModel, ConfigDict, Field

from agent.respaldo import ID_FRAGMENTO, problemas_de_comandos, problemas_de_estructura
from errors import StructuredOutputError
from extraction.chain import parse_structured_result
from state import ArtefactoDiagnostico, ArtefactoInvestigacion, CausaCierre, Diagnostico, Validacion

from .react import reintentando
from .validation import ID_INCIDENTE, afirmaciones_no_observadas

MENSAJE_SIN_DIAGNOSTICO = "No hay evidencia suficiente para dar un diagnóstico validado de esta consulta."
MOTIVOS_CIERRE: dict[CausaCierre, str] = {
    "evidencia_insuficiente_declarada": "el analista concluyó que la evidencia reunida no alcanza y no queda una "
    "búsqueda que pueda aportar evidencia nueva",
    "sin_evidencia": "la investigación no encontró evidencia utilizable",
    "cierre_del_supervisor": "el supervisor cerró la consulta sin un diagnóstico aprobado",
    "tope": "se alcanzó el máximo de delegaciones o de fallos de un especialista",
    "presupuesto": "se alcanzó el máximo de solicitudes al modelo de esta ejecución",
    "pasos": "se alcanzó el máximo de pasos del grafo",
    "decision_invalida": "el supervisor no devolvió una decisión válida",
    "control_final": "el informe final no pasó el control de respaldo",
    "error": "la consulta terminó por un error",
    "interrumpida": "la consulta se interrumpió",
    "diagnostico_aprobado": "diagnóstico aprobado por el validador",
}

INSTRUCCIONES = (
    "Eres el SINTETIZADOR del equipo. Recibes un diagnóstico ya validado, con sus elementos numerados, y decides qué "
    "va primero en el resumen para quien atiende el incidente: los hechos clave (1 a 3), la hipótesis principal y los "
    "pasos prioritarios (1 a 3). Responde solo con los números. No escribas texto: la respuesta se arma con los "
    "elementos que elijas, tal como fueron validados."
)


class Sintesis(BaseModel):
    """Decisión del sintetizador: qué elementos validados priorizar (números desde 1)."""

    model_config = ConfigDict(extra="forbid")

    hechos_clave: list[int] = Field(min_length=1, max_length=3, description="Números de las observaciones clave.")
    hipotesis_principal: int = Field(ge=1, description="Número de la hipótesis principal.")
    pasos_prioritarios: list[int] = Field(min_length=1, max_length=3, description="Números de los pasos primeros.")


def _sin_comillas(texto: str) -> str:
    return texto.strip().strip("«»\"'“”").strip().rstrip(".")


def _citas(ids: list[str]) -> str:
    return " ".join(f"[{i}]" for i in ids)


def informe(d: Diagnostico) -> str:
    """Las cuatro secciones del Módulo 5, armadas desde el diagnóstico aprobado (sin texto del modelo nuevo)."""
    hechos = [f"- «{_sin_comillas(o.texto)}» [{o.fuente}]" for o in d.observaciones]
    hipotesis = [
        f"- Hipótesis no confirmada (confianza {h.confianza}): {h.texto} {_citas(list(h.fuentes))}" for h in d.hipotesis
    ]
    pasos = [f"{n}. {p.texto} [{p.fuente}]" for n, p in enumerate(d.pasos, 1)]
    limitaciones = [f"- {x}" for x in d.limitaciones]
    secciones = (("Hechos", hechos), ("Hipótesis", hipotesis), ("Pasos", pasos), ("Limitaciones", limitaciones))
    return "\n\n".join("\n".join([f"## {titulo}", *items]) for titulo, items in secciones)


def numerado(d: Diagnostico) -> str:
    """Lo que ve el sintetizador: los elementos del diagnóstico aprobado, numerados por sección."""
    partes = ["Observaciones:", *[f"{n}. «{o.texto}» [{o.fuente}]" for n, o in enumerate(d.observaciones, 1)]]
    partes += ["Hipótesis:", *[f"{n}. {h.texto} (confianza {h.confianza})" for n, h in enumerate(d.hipotesis, 1)]]
    partes += ["Pasos:", *[f"{n}. {p.texto} [{p.fuente}]" for n, p in enumerate(d.pasos, 1)]]
    return "\n".join(partes)


def seleccion_valida(s: Sintesis, d: Diagnostico) -> bool:
    def en_rango(xs: list[int], total: int) -> bool:
        return len(set(xs)) == len(xs) and all(1 <= x <= total for x in xs)

    return (
        en_rango(s.hechos_clave, len(d.observaciones))
        and 1 <= s.hipotesis_principal <= len(d.hipotesis)
        and en_rango(s.pasos_prioritarios, len(d.pasos))
    )


def por_defecto(d: Diagnostico) -> Sintesis:
    return Sintesis(
        hechos_clave=list(range(1, min(3, len(d.observaciones)) + 1)),
        hipotesis_principal=1,
        pasos_prioritarios=list(range(1, min(3, len(d.pasos)) + 1)),
    )


def resumen(s: Sintesis, d: Diagnostico) -> str:
    """Resumen compuesto solo con elementos validados, en el orden que eligió el sintetizador."""
    hechos = "; ".join(
        f"«{_sin_comillas(d.observaciones[i - 1].texto)}» [{d.observaciones[i - 1].fuente}]" for i in s.hechos_clave
    )
    h = d.hipotesis[s.hipotesis_principal - 1]
    pasos = " ".join(
        f"({n}) {d.pasos[i - 1].texto} [{d.pasos[i - 1].fuente}]" for n, i in enumerate(s.pasos_prioritarios, 1)
    )
    return (
        f"**Resumen.** Hechos observados: {hechos}. Hipótesis principal, no confirmada (confianza {h.confianza}): "
        f"{h.texto} {_citas(list(h.fuentes))}. Pasos prioritarios: {pasos}"
    )


def problemas_del_informe(texto: str, investigacion: ArtefactoInvestigacion) -> list[str]:
    """Control final sobre la respuesta armada: estructura, hechos literales, comandos y transiciones no observadas."""
    incidentes = {i.incidente.id: i.incidente for i in investigacion.incidentes}
    fuentes = [f.texto for f in investigacion.fragmentos]
    observado = fuentes + [t for i in incidentes.values() for t in [*i.sintomas, *i.evidencia, *i.cambios_recientes]]
    valores = " ".join(observado).casefold()
    problemas = problemas_de_estructura(texto, incidentes) + problemas_de_comandos(texto, fuentes, valores)
    sin_citas = ID_INCIDENTE.sub("", texto)
    if no_observadas := afirmaciones_no_observadas(_fuera_de_comillas(sin_citas), valores):
        problemas.append(f"afirma cambios o transiciones que la evidencia no dice ({', '.join(no_observadas)})")
    return problemas


def _fuera_de_comillas(texto: str) -> str:
    return re.sub(r"«[^«»]*»", " ", texto)


async def sintetizar(
    model: BaseChatModel,
    diagnostico: ArtefactoDiagnostico,
    investigacion: ArtefactoInvestigacion,
    config: RunnableConfig,
    *,
    max_attempts: int = 2,
    secret: str | None = None,
    wait_max_s: float = 8.0,
) -> tuple[str, list[str], bool]:
    """Devuelve (respuesta final, problemas del control final, selección por defecto)."""
    d = diagnostico.diagnostico
    cadena = model.with_structured_output(Sintesis, include_raw=True) | RunnableLambda(
        lambda r: parse_structured_result(r, Sintesis)
    )
    mensajes = [SystemMessage(INSTRUCCIONES), HumanMessage(f"Diagnóstico validado:\n\n{numerado(d)}")]
    try:
        eleccion: Sintesis = await reintentando(
            cadena, max_attempts=max_attempts, secret=secret, wait_max_s=wait_max_s, agente="sintetizador"
        ).ainvoke(mensajes, config)
        por_defecto_usada = not seleccion_valida(eleccion, d)
    except StructuredOutputError:
        por_defecto_usada = True
    if por_defecto_usada:
        eleccion = por_defecto(d)  # el orden del diagnóstico: igual de validado, sin la priorización del modelo
    texto = f"{resumen(eleccion, d)}\n\n{informe(d)}"
    return texto, problemas_del_informe(texto, investigacion), por_defecto_usada


def mensaje_de_cierre(
    causa: CausaCierre,
    investigacion: ArtefactoInvestigacion | None,
    diagnostico: ArtefactoDiagnostico | None,
    validacion: Validacion | None,
) -> str:
    """Respuesta determinista sin diagnóstico validado: qué se reunió y qué falta. Sin hipótesis ni pasos."""
    lineas = [MENSAJE_SIN_DIAGNOSTICO, "", f"Motivo: {MOTIVOS_CIERRE[causa]}."]
    if investigacion and investigacion.tiene_evidencia:
        lineas.append(
            "Evidencia reunida: "
            + ", ".join(investigacion.ids())
            + ". Puede consultarse, pero no alcanzó para un diagnóstico aprobado."
        )
    faltan: list[str] = []
    if diagnostico:
        faltan += diagnostico.diagnostico.faltantes
    if validacion and not validacion.aprobado:
        faltan += [f"validación: {p}" for p in validacion.problemas[:3]]
    if investigacion:
        faltan += investigacion.pendientes[:4]
    if faltan:
        lineas += ["", "Qué falta:", *[f"- {f}" for f in dict.fromkeys(faltan)]]
    return "\n".join(lineas)


def fuentes_citadas(d: Diagnostico) -> tuple[list[str], list[str]]:
    """(fragmentos, incidentes) citados por el diagnóstico aprobado, en orden de aparición."""
    ids: list[Any] = [o.fuente for o in d.observaciones] + [f for h in d.hipotesis for f in h.fuentes]
    ids += [p.fuente for p in d.pasos]
    unicos = list(dict.fromkeys(ids))
    return [i for i in unicos if ID_FRAGMENTO.fullmatch(i)], [i for i in unicos if ID_INCIDENTE.fullmatch(i)]
