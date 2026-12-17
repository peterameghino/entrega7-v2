"""Grafo del orquestador multi-agente (Módulo 6): topología jerárquica con un supervisor que enruta.

    START -> supervisor --(Literal: decisión del supervisor)--> investigador -> supervisor
                                                              --> analista --> validador -> supervisor
                                                                           \\-> supervisor   (si no entregó)
                                                              --> sintetizador -> END     (diagnóstico aprobado)
                                                                              \\-> cierre  (control final falló)
                                                              --> cierre -> END           (sin diagnóstico validado)

Los especialistas siempre devuelven el control al supervisor. El validador es determinista y es el único camino a
una respuesta "validada". Cada nodo escribe solo sus campos del estado (`state.PROPIEDAD`), y se comprueba acá.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents import analysis, research, supervisor, synthesis
from agents.validation import validar
from errors import StructuredOutputError
from state import (
    PROPIEDAD,
    Agente,
    ArtefactoDiagnostico,
    ArtefactoInvestigacion,
    CausaCierre,
    EstadoOrquestador,
    ResultadoConsulta,
    TipoResultado,
    Validacion,
    admitir,
    contribucion,
    diagnostico_vigente,
    investigacion_vigente,
    leer,
    validacion_vigente,
)

# Super-steps por consulta: 3 investigaciones (x2) + 3 análisis (x3) + primera decisión + síntesis y cierre = 18;
# con margen. El supervisor deja de delegar antes (destinos_admisibles); esto es solo el tope de respaldo.
RECURSION_LIMIT = 24


class Nodo(Protocol):
    def __call__(self, state: EstadoOrquestador, config: RunnableConfig) -> Awaitable[dict[str, Any]]: ...


class ViolacionDePropiedad(RuntimeError):
    """Un nodo intentó escribir un campo del estado que no le pertenece (error de programación)."""


def con_propiedad(agente: Agente, nodo: Nodo) -> Nodo:
    """Hace cumplir `PROPIEDAD`: el nodo solo escribe sus campos y solo registra aportes a su nombre."""
    permitidos = PROPIEDAD[agente]

    async def envuelto(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        cambio = await nodo(state, config)
        if ajenos := sorted(set(cambio) - permitidos):
            raise ViolacionDePropiedad(f"{agente} no puede escribir {', '.join(ajenos)}")
        if any(c["agente"] != agente for c in cambio.get("contribuciones", [])):
            raise ViolacionDePropiedad(f"{agente} no puede registrar aportes de otro agente")
        return cambio

    envuelto.__name__ = agente
    return envuelto


def rutear(state: EstadoOrquestador) -> Literal["investigador", "analista", "sintetizador", "cierre"]:
    decisiones = state.get("decisiones") or []
    return decisiones[-1]["destino"] if decisiones else "cierre"


def despues_del_analisis(state: EstadoOrquestador) -> Literal["validador", "supervisor"]:
    ultimo = state["contribuciones"][-1]
    return "validador" if ultimo["agente"] == "analista" and ultimo["estado"] == "ok" else "supervisor"


def despues_de_sintesis(state: EstadoOrquestador) -> Literal["cierre", "__end__"]:
    return "__end__" if state.get("resultado") else "cierre"


def problemas_de_la_validacion(estado: dict[str, Any], previo: ArtefactoDiagnostico | None) -> list[str]:
    """Los problemas con que el validador rechazó el último diagnóstico de esta consulta (para que el analista los
    corrija). Vacío si no hubo rechazo de ese diagnóstico."""
    validacion = leer(estado, "validacion", Validacion)
    if previo is None or validacion is None or validacion.consulta_id != estado["consulta_id"]:
        return []
    return list(validacion.problemas) if validacion.diagnostico_version == previo.version else []


def clasificar_cierre(
    ultimo_aporte: dict[str, Any],
    decision: dict[str, Any],
    investigacion: ArtefactoInvestigacion | None,
    diagnostico: ArtefactoDiagnostico | None,
) -> tuple[TipoResultado, CausaCierre]:
    """Tipo y causa del cierre, a partir de códigos (no del texto de las reglas).

    Distingue el cierre de dominio (`evidencia_insuficiente`) de los límites (`limite`) y de los fallos (`fallo`).
    """
    if ultimo_aporte.get("agente") == "sintetizador" and ultimo_aporte.get("estado") == "fallo":
        return "fallo", "control_final"
    causa = decision.get("causa")
    if causa == "decision_invalida":
        return "fallo", "decision_invalida"
    if causa in ("tope", "presupuesto", "pasos"):
        return "limite", causa
    if diagnostico is not None and not diagnostico.diagnostico.evidencia_suficiente:
        return "evidencia_insuficiente", "evidencia_insuficiente_declarada"
    if investigacion is None or not investigacion.tiene_evidencia:
        return "evidencia_insuficiente", "sin_evidencia"
    return "evidencia_insuficiente", "cierre_del_supervisor"


def build_graph(
    model: BaseChatModel,
    research_tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver[str] | None = None,
    *,
    max_attempts: int = 2,
    secret: str | None = None,
    wait_max_s: float = 8.0,
    solicitudes_restantes: Callable[[], int] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compila el orquestador. `research_tools` son las herramientas del Módulo 5 (`agent.build_tools`).

    `solicitudes_restantes` informa cuántas solicitudes al LLM le quedan a la ejecución (el tope de la CLI): con él,
    el supervisor no delega lo que ya no se puede pagar y cierra como `limite` en lugar de agotar el tope.
    """
    opciones: dict[str, Any] = {"max_attempts": max_attempts, "secret": secret, "wait_max_s": wait_max_s}
    investigador_react = research.build_research_agent(model, research_tools, **opciones)

    async def nodo_supervisor(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        restantes = solicitudes_restantes() if solicitudes_restantes else None
        decision = await supervisor.decidir(model, dict(state), config, restantes=restantes, **opciones)
        return {
            "decisiones": [*state["decisiones"], admitir(decision)],
            "contribuciones": contribucion(
                "supervisor", state["consulta_id"], "decidir", "ok", supervisor.resumen(decision)
            ),
        }

    async def nodo_investigador(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        consulta_id = state["consulta_id"]
        previo = investigacion_vigente(dict(state))
        try:
            artefacto = await research.investigar(
                investigador_react,
                consulta_id,
                state["consulta"],
                state["decisiones"][-1]["instruccion"],
                previo,
                config,
            )
        except StructuredOutputError as exc:
            resumen = f"el modelo no devolvió una respuesta utilizable ({exc.kind})"
            return {"contribuciones": contribucion("investigador", consulta_id, "investigar", "fallo", resumen)}
        return {
            "investigacion": admitir(artefacto),
            "contribuciones": contribucion(
                "investigador", consulta_id, "investigar", "ok", research.resumen(artefacto), artefacto.version
            ),
        }

    async def nodo_analista(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        consulta_id = state["consulta_id"]
        investigacion = investigacion_vigente(dict(state))
        if investigacion is None:  # las reglas del supervisor lo impiden; se registra si igual ocurre
            return {"contribuciones": contribucion("analista", consulta_id, "analizar", "fallo", "sin investigación")}
        estado_dict = dict(state)
        previo = supervisor.ultimo_diagnostico(estado_dict)
        try:
            artefacto, llamadas = await analysis.analizar(
                model,
                consulta_id,
                state["consulta"],
                state["decisiones"][-1]["instruccion"],
                investigacion,
                previo,
                config,
                problemas_previos=problemas_de_la_validacion(estado_dict, previo),
                **opciones,
            )
        except StructuredOutputError as exc:
            resumen = f"el modelo no devolvió una respuesta utilizable ({exc.kind})"
            return {"contribuciones": contribucion("analista", consulta_id, "analizar", "fallo", resumen)}
        if artefacto is None:
            usadas = ", ".join(f"{c.herramienta}:{c.estado}" for c in llamadas) or "ninguna"
            resumen = f"no entregó un diagnóstico válido dentro de su presupuesto (llamadas: {usadas})"
            return {"contribuciones": contribucion("analista", consulta_id, "analizar", "fallo", resumen)}
        return {
            "diagnostico": admitir(artefacto),
            "contribuciones": contribucion(
                "analista", consulta_id, "analizar", "ok", analysis.resumen(artefacto), artefacto.version
            ),
        }

    async def nodo_validador(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        consulta_id = state["consulta_id"]
        investigacion = investigacion_vigente(dict(state))
        artefacto = leer(dict(state), "diagnostico", ArtefactoDiagnostico)
        if investigacion is None or artefacto is None:
            raise RuntimeError("el validador necesita una investigación y un diagnóstico")
        validacion = validar(consulta_id, state["consulta"], investigacion, artefacto)
        resumen = "aprobado" if validacion.aprobado else "rechazado: " + "; ".join(validacion.problemas)
        return {
            "validacion": admitir(validacion),
            "contribuciones": contribucion(
                "validador",
                consulta_id,
                "validar",
                "ok" if validacion.aprobado else "rechazado",
                resumen,
                validacion.diagnostico_version,
            ),
        }

    async def nodo_sintetizador(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        consulta_id = state["consulta_id"]
        estado = dict(state)
        investigacion, diagnostico = investigacion_vigente(estado), diagnostico_vigente(estado)
        validacion = validacion_vigente(estado)
        if not (investigacion and diagnostico and validacion and validacion.aprobado):
            raise RuntimeError("el sintetizador necesita un diagnóstico aprobado sobre la investigación actual")
        texto, problemas, por_defecto = await synthesis.sintetizar(
            model, diagnostico, investigacion, config, **opciones
        )
        if problemas:
            resumen = "el informe final no pasó el control: " + "; ".join(problemas)
            return {"contribuciones": contribucion("sintetizador", consulta_id, "sintetizar", "fallo", resumen)}
        fragmentos, incidentes = synthesis.fuentes_citadas(diagnostico.diagnostico)
        resultado = ResultadoConsulta(
            tipo="validada",
            causa="diagnostico_aprobado",
            motivo="diagnóstico aprobado por el validador",
            fuentes=fragmentos,
            incidentes=incidentes,
            investigacion_version=investigacion.version,
            diagnostico_version=diagnostico.version,
            seleccion_por_defecto=por_defecto,
        )
        return {
            "messages": [AIMessage(texto, name="sintetizador")],
            "resultado": admitir(resultado),
            "contribuciones": contribucion(
                "sintetizador",
                consulta_id,
                "sintetizar",
                "ok",
                "respuesta final desde el diagnóstico aprobado"
                + (" (orden por defecto: la selección del modelo no fue válida)" if por_defecto else ""),
                diagnostico.version,
            ),
        }

    async def nodo_cierre(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        consulta_id = state["consulta_id"]
        estado = dict(state)
        ultimo = state["contribuciones"][-1] if state["contribuciones"] else {}
        decision = state["decisiones"][-1] if state["decisiones"] else {}
        investigacion = investigacion_vigente(estado)
        ultimo_diag = supervisor.ultimo_diagnostico(estado)
        tipo, causa = clasificar_cierre(ultimo, decision, investigacion, ultimo_diag)
        diagnostico = ultimo_diag
        validacion = leer(estado, "validacion", Validacion)
        validacion = validacion if validacion and validacion.consulta_id == consulta_id else None
        texto = synthesis.mensaje_de_cierre(causa, investigacion, diagnostico, validacion)
        motivo = synthesis.MOTIVOS_CIERRE[causa]
        if decision.get("regla") or decision.get("motivo"):
            motivo += f" ({decision.get('regla') or decision.get('motivo')})"[:400]
        resultado = ResultadoConsulta(
            tipo=tipo,
            causa=causa,
            motivo=motivo,
            incidentes=[i.incidente.id for i in investigacion.incidentes] if investigacion else [],
            investigacion_version=investigacion.version if investigacion else None,
            diagnostico_version=diagnostico.version if diagnostico else None,
        )
        return {
            "messages": [AIMessage(texto, name="cierre")],
            "resultado": admitir(resultado),
            "contribuciones": contribucion("cierre", consulta_id, "cerrar", "ok", f"{tipo} ({causa}): {motivo}"),
        }

    nodos: dict[Agente, Nodo] = {
        "supervisor": nodo_supervisor,
        "investigador": nodo_investigador,
        "analista": nodo_analista,
        "validador": nodo_validador,
        "sintetizador": nodo_sintetizador,
        "cierre": nodo_cierre,
    }
    grafo = StateGraph(EstadoOrquestador)
    for agente, nodo in nodos.items():
        grafo.add_node(agente, con_propiedad(agente, nodo))
    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges(
        "supervisor",
        rutear,
        {"investigador": "investigador", "analista": "analista", "sintetizador": "sintetizador", "cierre": "cierre"},
    )
    grafo.add_edge("investigador", "supervisor")
    grafo.add_conditional_edges(
        "analista", despues_del_analisis, {"validador": "validador", "supervisor": "supervisor"}
    )
    grafo.add_edge("validador", "supervisor")
    grafo.add_conditional_edges("sintetizador", despues_de_sintesis, {"cierre": "cierre", END: END})
    grafo.add_edge("cierre", END)
    return grafo.compile(checkpointer=checkpointer, name="orquestador")
