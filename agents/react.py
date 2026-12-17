"""Bucle ReAct acotado que comparten los especialistas: un subgrafo propio, sin checkpointer, con su propio contexto.

    START -> modelo --(pidió herramientas)--> herramientas -> modelo        (ciclo)
                    --(no pidió, o terminó)--> END

Reutiliza las piezas del Módulo 5 (`ToolNode`, `tools_condition`, `validar_respuesta`, reintentos con `AttemptLog`).
El subgrafo se compila con `checkpointer=False`: corre como una llamada de función dentro del nodo del especialista
en el grafo padre, que es la unidad que se guarda en SQLite. Sus mensajes nunca llegan al estado compartido.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from agent.graph import validar_respuesta
from agent.tools import resultado_error
from extraction.chain import AttemptLog

MENSAJE_SIN_PRESUPUESTO = "Se agotaron los pasos de este especialista para esta delegación."


class EstadoEspecialista(MessagesState):
    llamadas_modelo: int  # solicitudes al modelo hechas en esta delegación (sin contar reintentos)


def reintentando(runnable: Any, *, max_attempts: int, secret: str | None, wait_max_s: float, agente: str) -> Any:
    """El runnable con el reintento acotado del Módulo 2 y una etiqueta para contar solicitudes por agente."""
    intentos = AttemptLog(secret)
    return runnable.with_retry(
        retry_if_exception_type=intentos.should_retry,
        wait_exponential_jitter=True,
        exponential_jitter_params={"max": wait_max_s, "jitter": min(1.0, wait_max_s)},
        stop_after_attempt=max_attempts,
    ).with_config(tags=[f"agente:{agente}"])


def build_react(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    instrucciones: str,
    *,
    agente: str,
    max_llamadas_modelo: int,
    max_llamadas_herramientas: int,
    terminado: Callable[[Sequence[AnyMessage]], bool] = lambda _: False,
    tool_choice: str | None = None,
    herramienta_final: str | None = None,
    max_attempts: int = 2,
    secret: str | None = None,
    wait_max_s: float = 8.0,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compila el bucle de un especialista.

    - `max_llamadas_modelo`: tope de solicitudes al modelo por delegación; en la última, si el modelo todavía pide
      herramientas, las llamadas se descartan (cierre controlado, sin llamadas pendientes).
    - `max_llamadas_herramientas`: tope de ejecuciones de herramientas por delegación (las demás devuelven `limite`);
      no cuenta la `herramienta_final`.
    - `terminado`: condición propia del especialista (p. ej. el analista entregó un diagnóstico válido).
    - `herramienta_final`: en la última llamada, el modelo queda obligado a usar esta herramienta (`tool_choice` con
      su nombre): el analista siempre llega a entregar, sin depender de que el prompt lo convenza.
    """
    enlazado = model.bind_tools(tools, tool_choice=tool_choice) if tool_choice else model.bind_tools(tools)
    llamar = enlazado | RunnableLambda(validar_respuesta)
    llamar_final = (
        model.bind_tools(tools, tool_choice=herramienta_final) | RunnableLambda(validar_respuesta)
        if herramienta_final
        else llamar
    )

    async def modelo(state: EstadoEspecialista, config: RunnableConfig) -> dict[str, Any]:
        ultima = state["llamadas_modelo"] + 1 >= max_llamadas_modelo
        texto = instrucciones
        if ultima and herramienta_final:
            texto += f"\n\nEsta es tu última llamada: usa ahora {herramienta_final} con lo que ya verificaste."
        elif ultima and tool_choice is None:
            texto += "\n\nEsta es tu última llamada: no quedan pasos para herramientas. Responde ahora con lo obtenido."
        con_reintento = reintentando(
            llamar_final if ultima else llamar,
            max_attempts=max_attempts,
            secret=secret,
            wait_max_s=wait_max_s,
            agente=agente,
        )
        respuesta: AIMessage = await con_reintento.ainvoke([SystemMessage(texto), *state["messages"]], config)
        if ultima and respuesta.tool_calls and tool_choice is None:
            respuesta = AIMessage(MENSAJE_SIN_PRESUPUESTO, id=respuesta.id)
        return {"messages": [respuesta], "llamadas_modelo": state["llamadas_modelo"] + 1}

    async def limitar(
        request: ToolCallRequest, ejecutar: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
    ) -> ToolMessage | Command[Any]:
        llamada = request.tool_call
        nombre, id_ = llamada["name"], str(llamada["id"])
        # La herramienta final (la entrega del analista) no consume ni está sujeta al tope: es la salida del
        # especialista, no una consulta más. Así el tope acota el trabajo sin impedir entregar.
        pedidas = [
            c["id"]
            for m in request.state["messages"]
            if isinstance(m, AIMessage)
            for c in m.tool_calls
            if c["name"] != herramienta_final
        ]
        if nombre != herramienta_final and pedidas.index(llamada["id"]) >= max_llamadas_herramientas:
            return ToolMessage(resultado_error(nombre, "limite"), name=nombre, tool_call_id=id_, status="error")
        if request.tool is None:
            return ToolMessage(
                resultado_error(nombre, "herramienta_desconocida"), name=nombre, tool_call_id=id_, status="error"
            )
        return await ejecutar(request)

    def despues_del_modelo(state: EstadoEspecialista) -> str:
        # En la última llamada sin tool_choice las llamadas ya se descartaron; con tool_choice forzado (analista) la
        # última llamada todavía se ejecuta (puede ser la entrega) y después el subgrafo termina.
        return "herramientas" if tools_condition(state["messages"]) == "tools" else END

    def despues_de_herramientas(state: EstadoEspecialista) -> str:
        if terminado(state["messages"]) or state["llamadas_modelo"] >= max_llamadas_modelo:
            return END
        return "modelo"

    grafo = StateGraph(EstadoEspecialista)
    grafo.add_node("modelo", modelo)
    grafo.add_node("herramientas", ToolNode(list(tools), awrap_tool_call=limitar))
    grafo.add_edge(START, "modelo")
    grafo.add_conditional_edges("modelo", despues_del_modelo, {"herramientas": "herramientas", END: END})
    grafo.add_conditional_edges("herramientas", despues_de_herramientas, {"modelo": "modelo", END: END})
    return grafo.compile(checkpointer=False, name=agente)


# Clave interna con la que LangGraph 1.2 propaga `durability` a los grafos invocados dentro de un nodo. Un subgrafo
# con `checkpointer=False` que hereda "sync" falla al esperar un checkpoint que nunca escribe (AttributeError
# `_put_checkpoint_fut` en langgraph 1.2.25). El subgrafo no persiste nada, así que se le quita la herencia.
_CLAVE_DURABILIDAD = "__pregel_durability"


def config_subgrafo(config: RunnableConfig, max_llamadas_modelo: int) -> RunnableConfig:
    """Config del subgrafo: callbacks y etiquetas del padre, su propio `recursion_limit` y sin durabilidad heredada."""
    configurable = {k: v for k, v in (config.get("configurable") or {}).items() if k != _CLAVE_DURABILIDAD}
    # recursion_limit: modelo + herramientas por llamada, más el super-step de margen.
    return {**config, "configurable": configurable, "recursion_limit": 2 * max_llamadas_modelo + 1}
