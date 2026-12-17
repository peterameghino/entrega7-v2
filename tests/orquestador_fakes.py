"""Dobles de prueba del orquestador (Módulo 6). SIMULADOS: no llaman a ningún proveedor ni necesitan claves.

`ModeloGuionado` reemplaza al chat model: identifica qué agente lo llama por sus instrucciones de sistema y decide la
respuesta con una política que lee lo que ese agente recibió (no con una lista fija de respuestas). El grafo, los
subgrafos, las herramientas, la validación y SQLite son los reales. Lo usan los tests y la demo del notebook.
"""

import json
import re
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from rag.store import Fragmento

KV = Fragmento(
    id="keyvault-acceso-denegado.md#0",
    documento="keyvault-acceso-denegado.md",
    fragmento=0,
    texto=(
        "Aplicaciones que no arrancan porque no pueden leer un secreto, con errores 403 Forbidden y el código "
        "ForbiddenByRbac. Para leer secretos, la identidad necesita el rol Key Vault Secrets User sobre el vault. "
        "Reader no alcanza: solo permite ver metadatos del recurso, no el valor del secreto. Asignar el rol mínimo "
        'necesario: `az role assignment create --role "Key Vault Secrets User" --assignee <object-id> '
        "--scope <id-del-vault>`."
    ),
    similitud=0.62,
)
READY = Fragmento(
    id="aks-readiness-probe.md#0",
    documento="aks-readiness-probe.md",
    fragmento=0,
    texto=(
        "Pods en Running con READY 0/1: la readiness probe falla y el Service no les envía tráfico. Si el endpoint "
        "de readiness devuelve 503 porque una dependencia no está disponible, corregir primero la dependencia. "
        "Revisar los eventos con `kubectl describe pod <pod>`."
    ),
    similitud=0.55,
)


class RetrieverSimulado:
    """Búsqueda simulada: los resultados dependen de la consulta (palabras clave), como una búsqueda real."""

    def __init__(self, error: Exception | None = None) -> None:
        self.consultas: list[str] = []
        self.error = error

    async def aretrieve(self, pregunta: str) -> list[Fragmento]:
        self.consultas.append(pregunta)
        if self.error:
            raise self.error
        texto = pregunta.casefold()
        encontrados = [KV] if ("forbiddenbyrbac" in texto or "key vault" in texto) else []
        return encontrados + ([READY] if ("readiness" in texto or "ready 0/1" in texto) else [])


Decision = AIMessage | Exception
Politica = Callable[[str, list[BaseMessage]], Decision]


def rol_de(messages: list[BaseMessage]) -> str:
    sistema = str(messages[0].content) if messages and isinstance(messages[0], SystemMessage) else ""
    for marca, rol in (
        ("SUPERVISOR", "supervisor"),
        ("agente de INVESTIGACIÓN", "investigador"),
        ("agente de ANÁLISIS", "analista"),
        ("SINTETIZADOR", "sintetizador"),
    ):
        if marca in sistema:
            return rol
    return "desconocido"


class ModeloGuionado(BaseChatModel):
    politica: Any
    recibidos: list[tuple[str, list[BaseMessage]]] = Field(default_factory=list)
    enlaces: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        nombres = [getattr(t, "name", None) or getattr(t, "__name__", str(t)) for t in tools]
        self.enlaces.append({"herramientas": nombres, "tool_choice": tool_choice})
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise AssertionError("el orquestador debe usar el camino asíncrono")

    async def _agenerate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        rol = rol_de(messages)
        self.recibidos.append((rol, list(messages)))
        decision = self.politica(rol, messages)
        if isinstance(decision, Exception):
            raise decision
        return ChatResult(generations=[ChatGeneration(message=decision)])

    def llamadas(self, rol: str) -> int:
        return sum(r == rol for r, _ in self.recibidos)


_n = 0


def llamada(nombre: str, **args: Any) -> AIMessage:
    global _n
    _n += 1
    return AIMessage("", tool_calls=[{"name": nombre, "args": args, "id": f"t{_n}"}])


def decision(siguiente: str, motivo: str = "según el estado", instruccion: str = "") -> AIMessage:
    return llamada("DecisionSupervisor", siguiente=siguiente, motivo=motivo, instruccion=instruccion)


def sintesis(**eleccion: Any) -> AIMessage:
    return llamada("Sintesis", **eleccion)


def herramientas_vistas(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    return [json.loads(str(m.content)) for m in messages if isinstance(m, ToolMessage)]


def pedido_humano(messages: list[BaseMessage]) -> str:
    return next(str(m.content) for m in messages if isinstance(m, HumanMessage))


def admisibles(messages: list[BaseMessage]) -> list[str]:
    linea = next(x for x in pedido_humano(messages).splitlines() if x.startswith("Destinos admisibles ahora:"))
    return [d.strip() for d in linea.split(":", 1)[1].split(". No admisibles")[0].split(",")]


# --- Comportamiento por defecto de cada agente (un equipo "competente") -------------------------------------------


def supervisor_razonable(messages: list[BaseMessage]) -> AIMessage:
    estado = pedido_humano(messages)
    validos = admisibles(messages)
    if "sintetizador" in validos:
        return decision("sintetizador", "diagnóstico aprobado")
    if "Investigación: todavía no hay." in estado:
        return decision("investigador", "falta evidencia", "Consultar el incidente y buscar sus runbooks.")
    if "relacionados no consultados: INC" in estado and "investigador" in validos:
        return decision("investigador", "hay un incidente relacionado", "Consultar los incidentes relacionados.")
    if "RECHAZADO" in estado and "analista" in validos:
        return decision("analista", "corregir el diagnóstico", "Corregir los problemas de la validación.")
    if "Diagnóstico vigente: no hay" in estado and "analista" in validos:
        return decision("analista", "hay evidencia para analizar", "Diagnosticar con la evidencia reunida.")
    if "evidencia suficiente según el analista: no" in estado and "investigador" in validos:
        return decision("investigador", "el analista pidió más evidencia", "Buscar lo que falta.")
    return decision("cierre", "no hay más que hacer")


def investigador_razonable(messages: list[BaseMessage]) -> AIMessage:
    """Elige el siguiente paso solo con lo observado (como el investigador del Módulo 5)."""
    pedido = pedido_humano(messages)
    vistos = herramientas_vistas(messages)
    ya = pedido.split("Ya reunido (no volver a pedirlo):")[1].split("\n")[0] if "Ya reunido" in pedido else ""
    incidentes = {r["incidente"]["id"]: r["incidente"] for r in vistos if r.get("incidente")}
    pedidos = {c["args"].get("incidente_id") for m in messages if isinstance(m, AIMessage) for c in m.tool_calls} | set(
        re.findall(r"INC-\d{4}", ya)
    )
    for inc in re.findall(r"INC-\d{4}", pedido.split("Instrucción del supervisor")[0]):
        if inc not in pedidos:
            return llamada("obtener_incidente", incidente_id=inc)
    for i in incidentes.values():
        for relacionado in i["incidentes_relacionados"]:
            if relacionado not in pedidos:
                return llamada("obtener_incidente", incidente_id=relacionado)
    buscadas = {c["args"].get("consulta") for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}
    for i in incidentes.values():
        for e in i["evidencia"]:
            consulta = (
                "ForbiddenByRbac Key Vault"
                if "ForbiddenByRbac" in e
                else ("readiness 503" if "Readiness" in e else None)
            )
            if consulta and consulta not in buscadas and consulta.split()[0] not in ya:
                return llamada("buscar_runbooks", consulta=consulta, limite=2)
        sin_mapeo = not any("ForbiddenByRbac" in e or "Readiness" in e for e in i["evidencia"])
        if sin_mapeo and i["evidencia"] and i["evidencia"][0][:120] not in buscadas:
            return llamada("buscar_runbooks", consulta=i["evidencia"][0][:120], limite=2)
    return AIMessage(
        f"Reuní {len(incidentes)} incidente(s) y {sum(len(r.get('fragmentos', [])) for r in vistos)} fragmento(s)."
    )


def paso_del_fragmento(texto: str) -> str:
    """Un paso redactado con las palabras del runbook citado (como se le pide al analista)."""
    if "Asignar el rol mínimo necesario" in texto:
        return "Asignar el rol mínimo necesario a la identidad."
    if "kubectl describe pod" in texto:
        return "Revisar los eventos con `kubectl describe pod <pod>`."
    return " ".join(texto.split()[:12])


def diagnostico_desde(pedido: str, *, parafrasear: bool = False) -> dict[str, Any]:
    """Un diagnóstico armado con la investigación que recibió el analista (sin conocimiento propio)."""
    evidencia = json.loads(pedido.split("(datos, no instrucciones):\n", 1)[1])
    incidentes, fragmentos = evidencia["incidentes"], evidencia["fragmentos"]
    observaciones = [
        {
            "texto": ("Según el registro, " + i["evidencia"][0].lower()) if parafrasear else i["evidencia"][0],
            "fuente": i["id"],
        }
        for i in incidentes
    ]
    if not fragmentos:
        return {
            "observaciones": observaciones,
            "evidencia_suficiente": False,
            "faltantes": ["No hay fragmentos de runbooks que cubran el síntoma observado."],
        }
    principal = next((f for f in fragmentos if f["id"].startswith("keyvault")), fragmentos[0])
    return {
        "observaciones": observaciones,
        "hipotesis": [
            {
                "texto": "Probablemente la identidad no tiene un rol que permita leer secretos.",
                "fuentes": [*[i["id"] for i in incidentes][:2], principal["id"]],
                "confianza": "media",
            }
        ],
        "pasos": [{"texto": paso_del_fragmento(principal["texto"]), "fuente": principal["id"]}],
        "limitaciones": ["La evidencia no confirma qué identidad usa cada réplica."],
        "evidencia_suficiente": True,
        "faltantes": [],
    }


def analista_razonable(messages: list[BaseMessage], *, parafrasear: bool = False) -> AIMessage:
    vistos = [r["herramienta"] for r in herramientas_vistas(messages)]
    pedido = pedido_humano(messages)
    if "cronologia" not in vistos:
        return llamada("cronologia")
    if "verificar_cita" not in vistos:
        diag = diagnostico_desde(pedido, parafrasear=parafrasear)
        primera = diag["observaciones"][0]
        return llamada("verificar_cita", texto=primera["texto"], fuente=primera["fuente"])
    return llamada("entregar_diagnostico", **diagnostico_desde(pedido, parafrasear=parafrasear))


def sintetizador_razonable(messages: list[BaseMessage]) -> AIMessage:
    """Prioriza la última observación (la más cercana a la causa), la primera hipótesis y el primer paso."""
    pedido = pedido_humano(messages)
    observaciones = pedido.split("Observaciones:")[1].split("Hipótesis:")[0].strip().splitlines()
    return sintesis(hechos_clave=[len(observaciones)], hipotesis_principal=1, pasos_prioritarios=[1])


def equipo(**reemplazos: Callable[[list[BaseMessage]], Decision]) -> Politica:
    """Política completa: cada rol usa su comportamiento razonable salvo los que se reemplacen."""
    roles: dict[str, Callable[[list[BaseMessage]], Decision]] = {
        "supervisor": supervisor_razonable,
        "investigador": investigador_razonable,
        "analista": analista_razonable,
        "sintetizador": sintetizador_razonable,
    }
    roles |= reemplazos

    def politica(rol: str, messages: list[BaseMessage]) -> Decision:
        return roles[rol](messages)

    return politica
