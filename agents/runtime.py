"""Ejecución del orquestador: una consulta por llamada, memoria en SQLite por `thread_id` y traza observable.

Persistencia (igual que el Módulo 5): `AsyncSqliteSaver` guarda un checkpoint por super-step. Cada nodo es atómico:
si el proceso muere a mitad de una consulta, el hilo queda con `next` pendiente y otro proceso puede

- reanudarla desde el último checkpoint (`reanudar=True`): no repite los nodos ya guardados; o
- cerrarla como fallida al recibir una consulta nueva, para que el hilo siga siendo utilizable.

Compatibilidad: el estado guarda `esquema`. Un hilo creado con otro esquema (u otra aplicación) se rechaza en lugar de
interpretarse mal; los artefactos se validan con Pydantic también al leerlos.
"""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from agent.runtime import validar_thread_id
from errors import InvalidInputError, LLMBadRequestError
from extraction.chain import classify_error
from rag.chain import MAX_QUESTION_CHARS
from rag.documents import PROJECT_ROOT
from state import (
    ESQUEMA_ESTADO,
    ArtefactoDiagnostico,
    ArtefactoInvestigacion,
    CausaCierre,
    ResultadoConsulta,
    TipoResultado,
    Validacion,
)

MEMORIA_PATH = PROJECT_ROOT / "memoria" / "orquestador.sqlite"
MENSAJE_INTERRUMPIDA = "La consulta anterior de este hilo se interrumpió y no se completó."
MENSAJE_FALLO = "Esta consulta no se completó por un error. No hay una respuesta para la consulta."
MENSAJE_LIMITE = "La consulta no terminó dentro del límite de pasos del grafo. No hay un diagnóstico validado."
MENSAJE_PRESUPUESTO = (
    "La consulta alcanzó el máximo de solicitudes al modelo de esta ejecución. No hay un diagnóstico validado."
)
# Herramienta -> especialista que la usa (cada herramienta pertenece a un solo agente).
DUENO_HERRAMIENTA = {
    "obtener_incidente": "investigador",
    "buscar_runbooks": "investigador",
    "cronologia": "analista",
    "verificar_cita": "analista",
    "entregar_diagnostico": "analista",
}


class PresupuestoAgotado(LLMBadRequestError):
    """El tope de solicitudes al LLM de la ejecución impidió una solicitud. La consulta se cierra como `limite`."""


class RegistroEventos(BaseCallbackHandler):
    """Eventos observables de una consulta, en orden: solicitudes al modelo y llamadas a herramientas con su estado.

    Sobrevive a un error a mitad de un nodo (los pasos del grafo solo se registran al terminar cada nodo). Guarda solo
    nombres, argumentos y estados: nunca prompts, respuestas completas, razonamiento ni credenciales.
    """

    def __init__(self) -> None:
        self.eventos: list[dict[str, Any]] = []
        self._herramientas: dict[UUID, dict[str, Any]] = {}

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        agentes = [t.split(":", 1)[1] for t in kwargs.get("tags") or [] if t.startswith("agente:")]
        self.eventos.append({"n": len(self.eventos) + 1, "tipo": "llm", "agente": agentes[-1] if agentes else None})

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.eventos.append({"n": len(self.eventos) + 1, "tipo": "llm_error", "error": type(error).__name__})

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        nombre = str((serialized or {}).get("name") or kwargs.get("name") or "")
        argumentos = dict(inputs or {})
        if nombre == "entregar_diagnostico":  # el diagnóstico completo queda en el artefacto, si se admite
            argumentos = {"evidencia_suficiente": argumentos.get("evidencia_suficiente")}
        evento = {
            "n": len(self.eventos) + 1,
            "tipo": "herramienta",
            "agente": DUENO_HERRAMIENTA.get(nombre),
            "herramienta": nombre,
            "argumentos": json.loads(json.dumps(argumentos, ensure_ascii=False, default=str)),
            "estado": None,
        }
        self._herramientas[run_id] = evento
        self.eventos.append(evento)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        evento = self._herramientas.pop(run_id, None)
        if evento is None:
            return
        contenido = getattr(output, "content", output)
        try:
            datos = json.loads(str(contenido))
            evento["estado"], evento["codigo_error"] = datos.get("estado"), datos.get("codigo_error")
        except ValueError:
            evento["estado"] = "ilegible"

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        evento = self._herramientas.pop(run_id, None)
        if evento is not None:
            evento["estado"], evento["codigo_error"] = "excepcion", type(error).__name__


def huella_del_codigo() -> str:
    """SHA-256 abreviado del código que ejecuta el orquestador (sin importar el fin de línea)."""
    rutas = [PROJECT_ROOT / "state.py", PROJECT_ROOT / "graph.py"]
    rutas += sorted((PROJECT_ROOT / "agents").glob("*.py")) + sorted((PROJECT_ROOT / "agent").glob("*.py"))
    h = hashlib.sha256()
    for ruta in rutas:
        h.update(ruta.relative_to(PROJECT_ROOT).as_posix().encode() + b"\0" + ruta.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _paso(numero: int, nodo: str, cambio: dict[str, Any] | None) -> dict[str, Any]:
    """Vista observable de un super-step: qué decidió o aportó el nodo. Nunca prompts ni razonamiento interno."""
    cambio = cambio or {}
    paso: dict[str, Any] = {"paso": numero, "nodo": nodo}
    paso["aportes"] = [
        {k: c[k] for k in ("agente", "accion", "estado", "version", "resumen")}
        for c in cambio.get("contribuciones", [])
    ]
    if nodo == "supervisor" and cambio.get("decisiones"):
        paso["decision"] = cambio["decisiones"][-1]
    if nodo == "investigador" and cambio.get("investigacion"):
        inv = ArtefactoInvestigacion.model_validate(cambio["investigacion"])
        paso["investigacion"] = {
            "version": inv.version,
            "llamadas": [c.model_dump() for c in inv.llamadas if c.ronda == inv.version],
            "incidentes": [i.incidente.id for i in inv.incidentes],
            "fragmentos": [f.id for f in inv.fragmentos],
            "pendientes": inv.pendientes,
            "notas": inv.notas,
        }
    if nodo == "analista" and cambio.get("diagnostico"):
        diag = ArtefactoDiagnostico.model_validate(cambio["diagnostico"])
        paso["diagnostico"] = {
            "version": diag.version,
            "basado_en_investigacion": diag.basado_en_investigacion,
            "llamadas": [c.model_dump() for c in diag.llamadas],
            **diag.diagnostico.model_dump(),
        }
    if nodo == "validador" and cambio.get("validacion"):
        paso["validacion"] = Validacion.model_validate(cambio["validacion"]).model_dump()
    if cambio.get("resultado"):
        paso["resultado"] = cambio["resultado"]
    return paso


class Orquestador:
    """Ejecuta consultas sobre el grafo compilado con checkpointer."""

    def __init__(
        self,
        grafo: CompiledStateGraph[Any, Any, Any, Any],
        *,
        recursion_limit: int,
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

    async def _estado_compatible(self, config: RunnableConfig) -> Any:
        previo = await self.grafo.aget_state(config)
        if previo.values and previo.values.get("esquema") != ESQUEMA_ESTADO:
            raise InvalidInputError(
                f"El hilo no es compatible con esta versión (esquema {previo.values.get('esquema')!r}, se espera "
                f"{ESQUEMA_ESTADO}): usar otro --thread o otro archivo de memoria"
            )
        try:  # un checkpoint alterado o de otra versión no se interpreta a medias
            for campo, modelo in (
                ("investigacion", ArtefactoInvestigacion),
                ("diagnostico", ArtefactoDiagnostico),
                ("validacion", Validacion),
                ("resultado", ResultadoConsulta),
            ):
                if previo.values.get(campo):
                    modelo.model_validate(previo.values[campo])
        except ValidationError:
            raise InvalidInputError(
                "El checkpoint del hilo no cumple los contratos de estado: usar otro --thread"
            ) from None
        return previo

    async def consultar(self, pregunta: str | None, thread_id: str, *, reanudar: bool = False) -> dict[str, Any]:
        """Ejecuta (o reanuda) una consulta y devuelve su traza observable.

        Un límite de pasos agotado es un resultado (`tipo="limite"`). Un error del proveedor se lanza traducido a
        `errors.py`, después de cerrar la consulta para que el hilo quede utilizable.
        """
        validar_thread_id(thread_id)
        config = self._config(thread_id)
        previo = await self._estado_compatible(config)
        traza: dict[str, Any] = {
            "thread_id": thread_id,
            "inicio_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "recursion_limit": self.recursion_limit,
            "checkpoint_recuperado": previo.config["configurable"].get("checkpoint_id") if previo.values else None,
            "mensajes_recuperados": len(previo.values.get("messages", [])),
            "aportes_recuperados": len(previo.values.get("contribuciones", [])),
        }
        entrada: dict[str, Any] | None
        if reanudar:
            if pregunta:
                raise InvalidInputError("--reanudar continúa la consulta interrumpida: no recibe una pregunta nueva")
            if not previo.next:
                raise InvalidInputError("No hay una consulta interrumpida que reanudar en este hilo")
            entrada = None
            traza |= {
                "reanudada": True,
                "pendiente_al_reanudar": list(previo.next),
                "consulta": previo.values["consulta"],
            }
        else:
            pregunta = (pregunta or "").strip()
            if not pregunta:
                raise InvalidInputError("La pregunta no puede estar vacía")
            if len(pregunta) > MAX_QUESTION_CHARS:
                raise InvalidInputError(f"La pregunta excede el máximo de {MAX_QUESTION_CHARS} caracteres")
            if previo.next:  # un proceso anterior murió a mitad de una consulta y no se pidió reanudarla
                await self._cerrar(config, MENSAJE_INTERRUMPIDA, "fallo", "interrumpida")
                traza["consulta_interrumpida_cerrada"] = True
            humanos = sum(isinstance(m, HumanMessage) for m in previo.values.get("messages", []))
            entrada = {
                "messages": [HumanMessage(pregunta)],
                "esquema": ESQUEMA_ESTADO,
                "consulta_id": f"c{humanos + 1}",
                "consulta": pregunta,
                "investigacion": {},
                "diagnostico": {},
                "validacion": {},
                "decisiones": [],
                "resultado": {},
            }
            traza |= {"reanudada": False, "consulta": pregunta}
        pasos: list[dict[str, Any]] = []
        eventos = RegistroEventos()
        traza["pasos"] = pasos
        config_consulta: RunnableConfig = {**config, "callbacks": [*self._callbacks, eventos]}
        try:
            # durability="sync": cada checkpoint se escribe antes del paso siguiente, así un proceso que muere a mitad
            # de un nodo deja guardado todo lo anterior (con "async" la última escritura podía perderse).
            async for actualizacion in self.grafo.astream(
                entrada, config_consulta, stream_mode="updates", durability="sync"
            ):
                for nodo, cambio in actualizacion.items():
                    pasos.append(_paso(len(pasos) + 1, nodo, cambio))
        except GraphRecursionError:
            await self._cerrar(config, MENSAJE_LIMITE, "limite", "pasos")
        except PresupuestoAgotado as exc:  # el tope de solicitudes de la ejecución: un límite, no un error
            await self._cerrar(config, MENSAJE_PRESUPUESTO, "limite", "presupuesto")
            traza["presupuesto_agotado"] = str(exc)
        except BaseException as exc:  # también una cancelación (Ctrl+C): el hilo no puede quedar a medias
            await self._cerrar(config, MENSAJE_FALLO, "fallo", "error")
            error = classify_error(exc, self._secret)
            traza["error"] = type(error).__name__
            await self._completar(traza, config, eventos)
            if isinstance(error, BaseException) and error is not exc:
                error.traza = traza  # type: ignore[attr-defined]
                raise error from None  # sin encadenar la excepción del SDK (su mensaje no está saneado)
            exc.traza = traza  # type: ignore[attr-defined]
            raise
        await self._completar(traza, config, eventos)
        return traza

    async def _completar(self, traza: dict[str, Any], config: RunnableConfig, eventos: "RegistroEventos") -> None:
        """Completa la traza desde el estado guardado: también cuando la consulta terminó con un error."""
        final = await self.grafo.aget_state(config)
        valores = final.values
        mensajes: list[AnyMessage] = valores.get("messages", [])
        consulta_id = valores.get("consulta_id")
        traza["consulta_id"] = consulta_id
        traza["ruta"] = [p["nodo"] for p in traza["pasos"]]
        traza["eventos"] = eventos.eventos
        traza["decisiones"] = valores.get("decisiones", [])
        traza["contribuciones"] = [c for c in valores.get("contribuciones", []) if c["consulta_id"] == consulta_id]
        traza["respuesta"] = mensajes[-1].text if mensajes else ""
        traza["resultado"] = valores.get("resultado", {})
        traza["mensajes_en_hilo"] = len(mensajes)
        traza["checkpoint_final"] = final.config["configurable"].get("checkpoint_id")
        traza["pendiente"] = list(final.next)

    async def _cerrar(self, config: RunnableConfig, texto: str, tipo: TipoResultado, causa: CausaCierre) -> None:
        """Deja el hilo consistente: agrega la respuesta final y el resultado como si los escribiera `cierre`."""
        estado = await self.grafo.aget_state(config)
        if not estado.values.get("messages"):
            return
        consulta_id = estado.values.get("consulta_id", "c0")
        resultado = ResultadoConsulta(tipo=tipo, causa=causa, motivo=texto).model_dump(mode="json")
        aporte = {
            "agente": "cierre",
            "consulta_id": consulta_id,
            "accion": "cerrar",
            "estado": "fallo" if tipo == "fallo" else "ok",
            "version": None,
            "resumen": f"{tipo} ({causa}): {texto}",
        }
        await self.grafo.aupdate_state(
            config,
            {"messages": [AIMessage(texto, name="cierre")], "resultado": resultado, "contribuciones": [aporte]},
            as_node="cierre",
        )


async def leer_hilo(grafo: CompiledStateGraph[Any, Any, Any, Any], thread_id: str) -> dict[str, Any]:
    """Estado guardado de un hilo, sin modelo ni credenciales: mensajes, aportes y último resultado."""
    estado = await grafo.aget_state({"configurable": {"thread_id": validar_thread_id(thread_id)}})
    valores = estado.values
    return {
        "thread_id": thread_id,
        "existe": bool(valores),
        "checkpoint": estado.config["configurable"].get("checkpoint_id") if valores else None,
        "pendiente": list(estado.next),
        "esquema": valores.get("esquema"),
        "mensajes": [
            {"rol": m.type, "autor": getattr(m, "name", None), "texto": m.text} for m in valores.get("messages", [])
        ],
        "contribuciones": valores.get("contribuciones", []),
        "ultimo_resultado": valores.get("resultado", {}),
    }


def ruta_memoria(path: Path | None) -> Path:
    return path or MEMORIA_PATH
