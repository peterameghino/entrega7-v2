"""Ejecución del agente: memoria en SQLite por `thread_id`, límite de pasos, cierre de turnos y traza observable."""

import hashlib
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from errors import InvalidInputError
from extraction.chain import classify_error
from rag.chain import MAX_QUESTION_CHARS
from rag.documents import PROJECT_ROOT

from .prompts import MENSAJE_FALLO, MENSAJE_LIMITE
from .schemas import ResultadoHerramienta, ResultadoTurno, TipoRespuesta
from .tools import resultado_error

MEMORIA_PATH = PROJECT_ROOT / "memoria" / "agente.sqlite"

# Super-steps por turno: cuatro rondas de herramientas (4 x 2) + respuesta + verificación + una corrección (2) = 12, más
# el super-step de margen que exige LangGraph para terminar sin GraphRecursionError.
RECURSION_LIMIT = 13

_THREAD_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@asynccontextmanager
async def abrir_checkpointer(path: Path = MEMORIA_PATH) -> AsyncIterator[AsyncSqliteSaver]:
    """`AsyncSqliteSaver` con la conexión abierta solo dentro del `async with`.

    El serializador solo reconstruye tipos conocidos por LangGraph: un archivo alterado no puede instanciar otras
    clases.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as conexion:
        yield AsyncSqliteSaver(conexion, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


def validar_thread_id(thread_id: str) -> str:
    if not _THREAD_ID.fullmatch(thread_id):
        raise InvalidInputError("thread_id debe tener entre 1 y 64 caracteres: letras sin acento, números, '-' o '_'")
    return thread_id


async def leer_historial(checkpointer: BaseCheckpointSaver[str], thread_id: str) -> list[AnyMessage]:
    """Mensajes guardados del hilo (vacío si no existe). No necesita modelo ni credenciales."""
    guardado = await checkpointer.aget_tuple({"configurable": {"thread_id": validar_thread_id(thread_id)}})
    return list(guardado.checkpoint["channel_values"].get("messages", [])) if guardado else []


def huella_del_codigo() -> str:
    """SHA-256 abreviado de `agent/*.py` (sin importar el fin de línea): qué implementación generó una traza."""
    h = hashlib.sha256()
    for ruta in sorted(Path(__file__).parent.glob("*.py")):
        h.update(ruta.name.encode() + b"\0" + ruta.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# --- Traza observable ----------------------------------------------------------------------------------------------


def describir_mensaje(mensaje: AnyMessage) -> dict[str, Any]:
    """Vista observable de un mensaje: texto visible, llamadas y resultados. Nunca razonamiento interno."""
    if isinstance(mensaje, ToolMessage):
        return {
            "rol": "tool",
            "herramienta": mensaje.name,
            "status": mensaje.status,
            "resultado": _resumir(str(mensaje.content)),
        }
    vista: dict[str, Any] = {"rol": mensaje.type}
    if mensaje.text.strip():
        vista["texto"] = mensaje.text
    if isinstance(mensaje, AIMessage) and mensaje.tool_calls:
        vista["llamadas"] = [{"herramienta": c["name"], "argumentos": c["args"]} for c in mensaje.tool_calls]
    return vista


def _resumir(contenido: str) -> dict[str, Any]:
    """El `ResultadoHerramienta` sin el texto completo de los fragmentos (está en los runbooks)."""
    try:
        resultado = ResultadoHerramienta.model_validate_json(contenido)
    except ValueError:
        return {"contenido": contenido[:200]}
    datos = resultado.model_dump(exclude_none=True, exclude={"fragmentos"})
    if resultado.fragmentos:
        datos["fragmentos"] = [
            {"id": f.id, "similitud": f.similitud, "inicio_texto": f.texto[:80]} for f in resultado.fragmentos
        ]
    return datos


def _describir_paso(numero: int, nodo: str, cambio: dict[str, Any] | None) -> dict[str, Any]:
    cambio = cambio or {}
    mensajes = [describir_mensaje(m) for m in cambio.get("messages", []) if not isinstance(m, RemoveMessage)]
    paso: dict[str, Any] = {"paso": numero, "nodo": nodo, "mensajes": mensajes}
    if nodo == "agente":
        paso["siguiente"] = "tools" if any("llamadas" in m for m in mensajes) else "verificar"
    elif nodo == "verificar" and cambio.get("observacion"):
        paso |= {"siguiente": "agente", "rechazo": cambio["observacion"]}
    else:
        if nodo == "verificar" and mensajes:
            # El borrador se cambió por la abstención, o se le quitó lo no respaldado (ver `respuesta`).
            paso["respuesta_reemplazada"] = True
        paso["siguiente"] = "fin" if nodo == "verificar" else "agente"
    return paso


# --- Agente --------------------------------------------------------------------------------------------------------


class AgenteIncidentes:
    """Ejecuta turnos de conversación sobre el grafo compilado con checkpointer."""

    def __init__(
        self,
        grafo: CompiledStateGraph[Any, Any, Any, Any],
        *,
        recursion_limit: int = RECURSION_LIMIT,
        secret: str | None = None,
        callbacks: Sequence[BaseCallbackHandler] = (),
    ) -> None:
        self.grafo = grafo
        self.recursion_limit = recursion_limit
        self._secret = secret
        self._callbacks = list(callbacks)

    def _config(self, thread_id: str) -> RunnableConfig:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self.recursion_limit,
            "callbacks": list(self._callbacks),
        }

    async def preguntar(self, pregunta: str, thread_id: str) -> dict[str, Any]:
        """Ejecuta un turno y devuelve su traza observable.

        Un límite de pasos agotado es un resultado (`tipo="limite"`). Un error del proveedor se lanza traducido a
        `errors.py`, después de cerrar el turno para que el hilo quede utilizable.
        """
        validar_thread_id(thread_id)
        if not pregunta.strip():
            raise InvalidInputError("La pregunta no puede estar vacía")
        if len(pregunta) > MAX_QUESTION_CHARS:
            raise InvalidInputError(f"La pregunta excede el máximo de {MAX_QUESTION_CHARS} caracteres")
        config = self._config(thread_id)
        previo = await self.grafo.aget_state(config)
        if previo.next:  # un proceso anterior se interrumpió a mitad de un turno
            await self._cerrar_turno(config, MENSAJE_FALLO, "fallo")
            previo = await self.grafo.aget_state(config)
        mensajes_previos: list[AnyMessage] = previo.values.get("messages", [])
        pasos: list[dict[str, Any]] = []
        traza: dict[str, Any] = {
            "thread_id": thread_id,
            "inicio_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "recursion_limit": self.recursion_limit,
            "checkpoint_recuperado": previo.config["configurable"].get("checkpoint_id") if mensajes_previos else None,
            "historial_recuperado": [describir_mensaje(m) for m in mensajes_previos],
            "pregunta": pregunta.strip(),
            "pasos": pasos,
        }
        entrada = {"messages": [HumanMessage(pregunta.strip())], "observacion": "", "correcciones": 0, "resultado": {}}
        try:
            async for actualizacion in self.grafo.astream(entrada, config, stream_mode="updates"):
                for nodo, cambio in actualizacion.items():
                    pasos.append(_describir_paso(len(pasos) + 1, nodo, cambio))
        except GraphRecursionError:
            await self._cerrar_turno(config, MENSAJE_LIMITE, "limite")
        except BaseException as exc:  # también una cancelación (Ctrl+C): el hilo no puede quedar a medias
            await self._cerrar_turno(config, MENSAJE_FALLO, "fallo")
            error = classify_error(exc, self._secret)
            if error is exc:
                raise
            raise error from None  # sin encadenar la excepción del SDK (su mensaje no está saneado)
        final = await self.grafo.aget_state(config)
        mensajes: list[AnyMessage] = final.values["messages"]
        traza["ruta"] = [p["nodo"] for p in pasos]
        traza["herramientas"] = [c for p in pasos for m in p["mensajes"] for c in m.get("llamadas", [])]
        traza["respuesta"] = mensajes[-1].text
        traza["verificacion"] = final.values["resultado"]
        traza["mensajes_en_hilo"] = len(mensajes)
        traza["checkpoint_final"] = final.config["configurable"]["checkpoint_id"]
        return traza

    async def _cerrar_turno(self, config: RunnableConfig, texto: str, tipo: TipoRespuesta) -> None:
        """Deja el hilo consistente: responde las llamadas pendientes y agrega un mensaje final del asistente.

        Sin esto, una llamada a herramienta sin resultado haría que el proveedor rechace los turnos siguientes.
        """
        estado = await self.grafo.aget_state(config)
        mensajes: list[AnyMessage] = estado.values.get("messages", [])
        if not mensajes:
            return
        respondidas = {m.tool_call_id for m in mensajes if isinstance(m, ToolMessage)}
        cambios: list[AnyMessage | RemoveMessage] = [
            ToolMessage(
                resultado_error(c["name"], "interno"), name=c["name"], tool_call_id=str(c["id"]), status="error"
            )
            for m in mensajes
            if isinstance(m, AIMessage)
            for c in m.tool_calls
            if c["id"] not in respondidas
        ]
        ultimo = mensajes[-1]
        if estado.next and isinstance(ultimo, AIMessage) and not ultimo.tool_calls:
            cambios.append(RemoveMessage(id=str(ultimo.id)))  # borrador que no llegó a verificarse
        cambios.append(AIMessage(texto))
        resultado = ResultadoTurno(tipo=tipo).model_dump()
        await self.grafo.aupdate_state(
            config, {"messages": cambios, "observacion": "", "resultado": resultado}, as_node="verificar"
        )
