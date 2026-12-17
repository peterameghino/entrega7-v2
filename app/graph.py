"""Grafo de una tarea (Módulo 7): el orquestador del Módulo 6 completo como subgrafo, más la aprobación humana.

    START -> diagnosticar -> evaluar_riesgo --(R1/R2/R3/R6: sin acción)-------------------------------------> END
                                            --(R5: acción leve)---------------------------> ejecutar_accion -> END
                                            --(R4: crítica)--> aprobacion --(aprobada)---> ejecutar_accion -> END
                                                                          --(rechazada)--> registrar_rechazo -> END

- `diagnosticar` invoca el grafo jerárquico del Módulo 6 (`graph.build_graph`, sin cambios: supervisor, investigador,
  analista, validador, síntesis y cierre). Se compila sin checkpointer propio, así que hereda el de la tarea (Redis)
  y guarda sus checkpoints en el namespace del nodo: el mismo hilo (`thread_id = job_id`) contiene todo.
- `evaluar_riesgo` aplica la política determinista de `app/hitl.py`.
- `aprobacion` llama a `interrupt()` con el contexto de la acción. El grafo se detiene, el checkpoint queda en Redis y
  el worker se libera. Al reanudar con `Command(resume=decision)` el nodo vuelve a ejecutarse desde el principio: por
  eso no tiene efectos antes del `interrupt()`, y la decisión se valida con Pydantic (una respuesta inválida termina
  la tarea como error técnico y nunca ejecuta la acción).
- `ejecutar_accion` es el único nodo con efectos (simulados) y está después de la aprobación. Antes de actuar,
  `verificar_autorizacion()` recalcula la propuesta con el catálogo y el registro vigente, exige que sea la misma que
  se guardó y que se presentó para aprobar y, si es crítica, una decisión con `aprobado: true`; si algo no coincide,
  no ejecuta nada. Después delega en un ejecutor idempotente por tarea.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import patch_config
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from agent.schemas import Incidente
from agents.runtime import MENSAJE_LIMITE, MENSAJE_PRESUPUESTO, PresupuestoAgotado
from app.hitl import (
    AccionNoAutorizada,
    EjecutorAcciones,
    contexto_aprobacion,
    evaluar_riesgo,
    verificar_autorizacion,
)
from app.schemas import DecisionRegistrada, SolicitudTarea
from graph import RECURSION_LIMIT, build_graph
from state import ESQUEMA_ESTADO, ResultadoConsulta

RECURSION_LIMIT_TAREA = 8  # super-steps del grafo de la tarea (4 como máximo); el del Módulo 6 se aplica aparte


class EstadoTarea(TypedDict, total=False):
    solicitud: dict[str, Any]  # SolicitudTarea
    diagnostico: dict[str, Any]  # {"resultado": ResultadoConsulta, "respuesta": texto final del orquestador}
    riesgo: dict[str, Any]  # EvaluacionRiesgo
    aprobacion: dict[str, Any]  # contexto que ve quien aprueba (solo si la acción es crítica)
    decision: dict[str, Any]  # DecisionRegistrada
    accion: dict[str, Any]  # {"estado": no_solicitada|no_propuesta|ejecutada|rechazada, ...}
    desenlace: Literal["DONE", "REJECTED"]


def entrada_orquestador(pregunta: str) -> dict[str, Any]:
    """Entrada de una consulta nueva del Módulo 6 (igual que `Orquestador.consultar` para el primer turno)."""
    return {
        "messages": [HumanMessage(pregunta)],
        "esquema": ESQUEMA_ESTADO,
        "consulta_id": "c1",
        "consulta": pregunta,
        "investigacion": {},
        "diagnostico": {},
        "validacion": {},
        "decisiones": [],
        "resultado": {},
    }


def _resultado_limite(causa: Literal["pasos", "presupuesto"], texto: str) -> dict[str, Any]:
    resultado = ResultadoConsulta(tipo="limite", causa=causa, motivo=texto).model_dump(mode="json")
    return {"resultado": resultado, "respuesta": texto}


def build_task_graph(
    model: BaseChatModel,
    research_tools: Sequence[BaseTool],
    incidentes: Mapping[str, Incidente],
    ejecutor: EjecutorAcciones,
    checkpointer: BaseCheckpointSaver[str] | None = None,
    *,
    secret: str | None = None,
    solicitudes_restantes: Callable[[], int] | None = None,
    max_attempts: int = 2,
    wait_max_s: float = 8.0,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    orquestador = build_graph(
        model,
        research_tools,
        secret=secret,
        solicitudes_restantes=solicitudes_restantes,
        max_attempts=max_attempts,
        wait_max_s=wait_max_s,
    )

    async def diagnosticar(state: EstadoTarea, config: RunnableConfig) -> dict[str, Any]:
        pregunta = state["solicitud"]["pregunta"]
        try:
            final = await orquestador.ainvoke(
                entrada_orquestador(pregunta), patch_config(config, recursion_limit=RECURSION_LIMIT)
            )
        except GraphRecursionError:  # mismos cierres acotados que la CLI del Módulo 6: un resultado, no un error
            return {"diagnostico": _resultado_limite("pasos", MENSAJE_LIMITE)}
        except PresupuestoAgotado:
            return {"diagnostico": _resultado_limite("presupuesto", MENSAJE_PRESUPUESTO)}
        mensajes = final.get("messages") or []
        respuesta = mensajes[-1].text if mensajes else ""
        return {"diagnostico": {"resultado": final.get("resultado") or {}, "respuesta": respuesta}}

    async def evaluar(state: EstadoTarea, config: RunnableConfig) -> dict[str, Any]:
        solicitud = SolicitudTarea.model_validate(state["solicitud"])
        incidente = incidentes.get(solicitud.incidente) if solicitud.incidente else None
        resultado = state["diagnostico"]["resultado"]
        evaluacion = evaluar_riesgo(solicitud, incidente, resultado.get("tipo"), resultado.get("incidentes") or ())
        cambio: dict[str, Any] = {"riesgo": evaluacion.model_dump(mode="json")}
        if evaluacion.requiere_aprobacion and incidente is not None:
            cambio["aprobacion"] = contexto_aprobacion(evaluacion, incidente, state["diagnostico"])
        elif evaluacion.propuesta is None:
            estado = "no_solicitada" if evaluacion.regla == "R1" else "no_propuesta"
            cambio |= {"accion": {"estado": estado, "motivo": evaluacion.motivo}, "desenlace": "DONE"}
        return cambio

    def despues_de_evaluar(state: EstadoTarea) -> Literal["aprobacion", "ejecutar_accion", "__end__"]:
        riesgo = state["riesgo"]
        if riesgo["requiere_aprobacion"]:
            return "aprobacion"
        return "ejecutar_accion" if riesgo["propuesta"] else "__end__"

    async def aprobacion(state: EstadoTarea, config: RunnableConfig) -> dict[str, Any]:
        valor = interrupt(state["aprobacion"])  # pausa: nada con efectos antes de esta línea
        decision = DecisionRegistrada.model_validate(valor)
        return {"decision": decision.model_dump(mode="json")}

    def despues_de_aprobar(state: EstadoTarea) -> Literal["ejecutar_accion", "registrar_rechazo"]:
        decision = state.get("decision") or {}
        return "ejecutar_accion" if decision.get("aprobado") is True else "registrar_rechazo"

    async def ejecutar_accion(state: EstadoTarea, config: RunnableConfig) -> dict[str, Any]:
        solicitud = SolicitudTarea.model_validate(state["solicitud"])
        decision = DecisionRegistrada.model_validate(state["decision"]) if state.get("decision") else None
        riesgo = verificar_autorizacion(  # falla cerrada: AccionNoAutorizada antes de cualquier efecto
            state["riesgo"],
            solicitud,
            incidentes.get(solicitud.incidente) if solicitud.incidente else None,
            state["diagnostico"]["resultado"],
            (state.get("aprobacion") or {}).get("accion_propuesta"),
            decision,
        )
        if riesgo.propuesta is None:  # no ocurre: verificar_autorizacion ya lo exige
            raise AccionNoAutorizada("no hay una acción propuesta")
        job_id = str(config["configurable"]["thread_id"])
        efecto = await ejecutor.ejecutar(job_id, riesgo.propuesta, decision)
        return {"accion": {"estado": "ejecutada", "efecto": efecto}, "desenlace": "DONE"}

    async def registrar_rechazo(state: EstadoTarea, config: RunnableConfig) -> dict[str, Any]:
        decision = DecisionRegistrada.model_validate(state["decision"])
        motivo = f"rechazada por {decision.operador}" + (f": {decision.comentario}" if decision.comentario else "")
        return {"accion": {"estado": "rechazada", "motivo": motivo, "efecto": None}, "desenlace": "REJECTED"}

    grafo = StateGraph(EstadoTarea)
    grafo.add_node("diagnosticar", diagnosticar)
    grafo.add_node("evaluar_riesgo", evaluar)
    grafo.add_node("aprobacion", aprobacion)
    grafo.add_node("ejecutar_accion", ejecutar_accion)
    grafo.add_node("registrar_rechazo", registrar_rechazo)
    grafo.add_edge(START, "diagnosticar")
    grafo.add_edge("diagnosticar", "evaluar_riesgo")
    grafo.add_conditional_edges(
        "evaluar_riesgo",
        despues_de_evaluar,
        {"aprobacion": "aprobacion", "ejecutar_accion": "ejecutar_accion", END: END},
    )
    grafo.add_conditional_edges(
        "aprobacion",
        despues_de_aprobar,
        {"ejecutar_accion": "ejecutar_accion", "registrar_rechazo": "registrar_rechazo"},
    )
    grafo.add_edge("ejecutar_accion", END)
    grafo.add_edge("registrar_rechazo", END)
    return grafo.compile(checkpointer=checkpointer, name="tarea")
