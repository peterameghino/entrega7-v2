"""Grafo ReAct explícito: StateGraph + ToolNode + tools_condition, con verificación de citas antes de terminar.

    START -> agente --(tools_condition: pidió herramientas)--> tools -> agente          (ciclo)
                    --(tools_condition: no pidió)-----------> verificar -> END
                                                              verificar -> agente       (una corrección como máximo)

El modelo decide qué herramienta usar (`bind_tools`): no hay ruteo por el texto de la pregunta.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from errors import StructuredOutputError
from extraction.chain import AttemptLog, is_truncated
from rag.schemas import MENSAJE_ABSTENCION

from .grounding import normalizar, ultimo_turno, verificar_respuesta
from .prompts import AVISO_ULTIMO_PASO, MENSAJE_LIMITE, SYSTEM_PROMPT, aviso_correccion
from .schemas import ResultadoHerramienta
from .tools import resultado_error

MAX_TURNOS_CONTEXTO = 6
MAX_LLAMADAS_HERRAMIENTAS = 8  # por turno, contando las llamadas en paralelo
MAX_CORRECCIONES = 1
# remaining_steps = recursion_limit - paso actual. LangGraph exige que sobre un super-step al terminar: si se usan
# todos, lanza GraphRecursionError. Usar una herramienta necesita después tools + agente + verificar, más ese margen;
# corregir una respuesta necesita después agente + verificar, más el margen.
PASOS_PARA_HERRAMIENTA = 4
PASOS_PARA_CORREGIR = 3


class EstadoAgente(MessagesState):
    """`messages` (historial, con el reducer `add_messages`) más el control del turno en curso.

    Los campos propios se reinician en cada turno (ver `AgenteIncidentes.preguntar`). Son tipos básicos para que el
    checkpoint se pueda leer sin reconstruir clases propias.
    """

    observacion: str  # por qué se rechazó la última respuesta ("" si no se rechazó)
    correcciones: int  # respuestas rechazadas en este turno
    resultado: dict[str, Any]  # ResultadoTurno serializado ({} hasta que termina el turno)
    remaining_steps: RemainingSteps  # lo administra LangGraph a partir de recursion_limit


def contexto_modelo(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Lo que ve el modelo: el turno actual completo y, de los anteriores, solo pregunta y respuesta final.

    El historial completo queda en SQLite; acá se acota para que el prompt no crezca sin límite.
    """
    inicios = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if not inicios:
        return list(messages)
    previos = [
        m
        for m in messages[inicios[-MAX_TURNOS_CONTEXTO:][0] : inicios[-1]]
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
    ]
    return [*previos, *messages[inicios[-1] :]]


def validar_respuesta(mensaje: AIMessage) -> AIMessage:
    """Rechaza (para reintentar) respuestas truncadas, vacías o con llamadas ilegibles: no llegan al historial."""
    if is_truncated(mensaje):
        raise StructuredOutputError("Respuesta truncada por el modelo", "truncated")
    if mensaje.invalid_tool_calls:
        raise StructuredOutputError("El modelo devolvió una llamada a herramienta ilegible", "malformed")
    if not mensaje.tool_calls and not mensaje.text.strip():
        raise StructuredOutputError("El modelo devolvió una respuesta vacía", "empty")
    return mensaje


async def _ejecutar_herramienta(
    request: ToolCallRequest, ejecutar: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
) -> ToolMessage | Command[Any]:
    """Envuelve cada llamada del ToolNode: límite por turno, herramienta inexistente y `status` coherente."""
    llamada = request.tool_call
    nombre = llamada["name"]

    def rechazo(contenido: str) -> ToolMessage:
        return ToolMessage(contenido, name=nombre, tool_call_id=str(llamada["id"]), status="error")

    turno = ultimo_turno(request.state["messages"])
    ids = [c["id"] for m in turno if isinstance(m, AIMessage) for c in m.tool_calls]
    if ids.index(llamada["id"]) >= MAX_LLAMADAS_HERRAMIENTAS:
        return rechazo(resultado_error(nombre, "limite"))
    if request.tool is None:
        return rechazo(resultado_error(nombre, "herramienta_desconocida"))
    mensaje = await ejecutar(request)
    if isinstance(mensaje, ToolMessage):
        resultado = ResultadoHerramienta.model_validate_json(str(mensaje.content))
        mensaje.status = "error" if resultado.estado == "error" else "success"
    return mensaje


def build_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver[str] | None = None,
    *,
    max_attempts: int = 2,
    secret: str | None = None,
    wait_max_s: float = 8.0,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compila el grafo. `max_attempts` acota los intentos de cada llamada al modelo (fallos transitorios o salida
    inválida)."""
    llamar = model.bind_tools(tools) | RunnableLambda(validar_respuesta)

    async def agente(state: EstadoAgente, config: RunnableConfig) -> dict[str, Any]:
        sin_pasos = state["remaining_steps"] < PASOS_PARA_HERRAMIENTA
        instrucciones = SYSTEM_PROMPT + (AVISO_ULTIMO_PASO if sin_pasos else "")
        if state["observacion"]:
            instrucciones += aviso_correccion(state["observacion"])
        intentos = AttemptLog(secret)
        con_reintento = llamar.with_retry(
            retry_if_exception_type=intentos.should_retry,
            wait_exponential_jitter=True,
            exponential_jitter_params={"max": wait_max_s, "jitter": min(1.0, wait_max_s)},
            stop_after_attempt=max_attempts,
        )
        respuesta = await con_reintento.ainvoke(
            [SystemMessage(instrucciones), *contexto_modelo(state["messages"])], config
        )
        if sin_pasos and respuesta.tool_calls:
            # No alcanzan los pasos para ejecutar la herramienta y responder: cierre controlado, sin llamada pendiente.
            respuesta = AIMessage(MENSAJE_LIMITE, id=respuesta.id)
        return {"messages": [respuesta], "observacion": ""}

    def verificar(state: EstadoAgente) -> dict[str, Any]:
        borrador = state["messages"][-1]
        problema, resultado = verificar_respuesta(state["messages"])
        correcciones = state["correcciones"]
        if problema and correcciones < MAX_CORRECCIONES and state["remaining_steps"] >= PASOS_PARA_CORREGIR:
            return {
                "messages": [RemoveMessage(id=str(borrador.id))],
                "observacion": problema,
                "correcciones": correcciones + 1,
            }
        resultado.correcciones = correcciones
        salida: dict[str, Any] = {"observacion": "", "resultado": resultado.model_dump()}
        if problema or (resultado.tipo == "abstencion" and borrador.text != MENSAJE_ABSTENCION):
            # Sin corrección posible, o abstención con agregados del modelo (p. ej. sugerencias sin respaldo): queda
            # solo el mensaje exacto, como en el RAG. Mismo id: reemplaza al borrador en el historial.
            salida["messages"] = [AIMessage(MENSAJE_ABSTENCION, id=borrador.id)]
        elif (texto := normalizar(state["messages"])) != borrador.text:
            salida["messages"] = [AIMessage(texto, id=borrador.id)]  # sin preámbulo ni elementos sin respaldo
        return salida

    def despues_de_verificar(state: EstadoAgente) -> str:
        return "agente" if state["observacion"] else END

    grafo = StateGraph(EstadoAgente)
    grafo.add_node("agente", agente)
    grafo.add_node("tools", ToolNode(list(tools), awrap_tool_call=_ejecutar_herramienta))
    grafo.add_node("verificar", verificar)
    grafo.add_edge(START, "agente")
    grafo.add_conditional_edges("agente", tools_condition, {"tools": "tools", END: "verificar"})
    grafo.add_edge("tools", "agente")
    grafo.add_conditional_edges("verificar", despues_de_verificar, {"agente": "agente", END: END})
    return grafo.compile(checkpointer=checkpointer)
