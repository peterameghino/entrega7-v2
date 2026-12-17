"""Aprobación humana (Módulo 7): política de riesgo, contexto para quien aprueba y acción SIMULADA idempotente.

Política de riesgo (determinista, versión `POLITICA_VERSION`; el modelo nunca decide ni autoriza):

| Regla | Condición | Resultado |
| --- | --- | --- |
| R1 | La tarea no pide una acción | solo lectura: sin aprobación |
| R2 | Se pide una acción pero el diagnóstico no fue validado | no se propone ninguna acción |
| R3 | El incidente no identifica un servicio sobre el cual actuar | no se propone ninguna acción |
| R6 | El diagnóstico validado no se refiere al incidente sobre el que se pide actuar | no se propone ninguna acción |
| R4 | La acción modifica un servicio en ejecución (reinicio, rollback) | crítica: aprobación humana obligatoria |
| R5 | La acción no modifica el servicio (anotar la bitácora del incidente) | baja: se ejecuta sin aprobación |

Las reglas se evalúan en el orden R1, R2, R3, R6 y después R4/R5. La acción propuesta se arma solo con el catálogo y
el registro del incidente: ningún servicio, número ni comando sale del texto del modelo, y el único dato del
diagnóstico que interviene es su resultado, que arma el cierre determinista del Módulo 6: el tipo (que depende del
validador) y los incidentes cuyos registros consultó la investigación. Antes de ejecutar, `verificar_autorizacion()`
vuelve a calcular la propuesta con los datos vigentes y la compara con la aprobada: si difieren, no se ejecuta nada
(falla cerrada).

El contexto de aprobación separa los hechos del incidente (del registro) de las cifras que el diagnóstico menciona y
el registro no contiene (por ejemplo, valores de ejemplo de un runbook). Esa lista es solo INFORMATIVA para quien
aprueba: no autoriza ni bloquea nada. El control de autorización son las reglas, la propuesta desde el catálogo, la
decisión humana y la verificación previa a la ejecución.

La ejecución es una SIMULACIÓN local: registra en Redis qué se habría hecho; no ejecuta comandos ni llama a sistemas
externos. Es idempotente por tarea (`SET NX`): una reanudación repetida no duplica el efecto.
"""

import json
import re
from collections.abc import Collection, Mapping
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict
from redis.asyncio import Redis
from redis.exceptions import WatchError

from agent.schemas import Incidente
from app.schemas import AccionId, DecisionRegistrada, SolicitudTarea, ahora

POLITICA_VERSION = "riesgo-v1"
NivelRiesgo = Literal["ninguno", "bajo", "critico"]


class Accion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: AccionId
    descripcion: str
    modifica_servicio: bool
    comando_simulado: str  # plantilla con {servicio}; nunca se ejecuta


CATALOGO: dict[str, Accion] = {
    a.id: a
    for a in (
        Accion(
            id="anotar_incidente",
            descripcion="Agregar el diagnóstico validado a la bitácora del incidente",
            modifica_servicio=False,
            comando_simulado="bitacora agregar --incidente {incidente}",
        ),
        Accion(
            id="reiniciar_despliegue",
            descripcion="Reiniciar los pods del despliegue del servicio (rollout restart)",
            modifica_servicio=True,
            comando_simulado="kubectl rollout restart deployment/{servicio} -n {entorno}",
        ),
        Accion(
            id="rollback_despliegue",
            descripcion="Volver el despliegue del servicio a la revisión anterior (rollout undo)",
            modifica_servicio=True,
            comando_simulado="kubectl rollout undo deployment/{servicio} -n {entorno}",
        ),
    )
}
SERVICIO_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")  # nombre de recurso de Kubernetes


class EvaluacionRiesgo(BaseModel):
    model_config = ConfigDict(frozen=True)

    politica: str = POLITICA_VERSION
    regla: Literal["R1", "R2", "R3", "R4", "R5", "R6"]
    nivel: NivelRiesgo
    requiere_aprobacion: bool
    motivo: str
    propuesta: dict[str, Any] | None = None  # acción concreta: catálogo + registro del incidente


def evaluar_riesgo(
    solicitud: SolicitudTarea,
    incidente: Incidente | None,
    tipo_diagnostico: str | None,
    incidentes_del_diagnostico: Collection[str] = (),
) -> EvaluacionRiesgo:
    """Aplica la política. `incidentes_del_diagnostico` son los incidentes del diagnóstico validado (los fija el
    validador del Módulo 6): si no incluyen el incidente sobre el que se pide actuar, no se propone nada (R6)."""
    if solicitud.accion is None:
        return EvaluacionRiesgo(
            regla="R1", nivel="ninguno", requiere_aprobacion=False, motivo="consulta de solo lectura: no pide acciones"
        )
    accion = CATALOGO[solicitud.accion]
    if tipo_diagnostico != "validada":
        return EvaluacionRiesgo(
            regla="R2",
            nivel="ninguno",
            requiere_aprobacion=False,
            motivo=f"no se propone '{accion.id}': el diagnóstico no fue validado ({tipo_diagnostico})",
        )
    if incidente is None or not SERVICIO_RE.fullmatch(incidente.servicio):
        return EvaluacionRiesgo(
            regla="R3",
            nivel="ninguno",
            requiere_aprobacion=False,
            motivo=f"no se propone '{accion.id}': el incidente no identifica un servicio sobre el cual actuar",
        )
    if incidente.id not in incidentes_del_diagnostico:
        return EvaluacionRiesgo(
            regla="R6",
            nivel="ninguno",
            requiere_aprobacion=False,
            motivo=f"no se propone '{accion.id}': el diagnóstico validado no se refiere a {incidente.id}",
        )
    propuesta = {
        "accion": accion.id,
        "descripcion": accion.descripcion,
        "incidente": incidente.id,
        "servicio": incidente.servicio,
        "entorno": incidente.entorno,
        "severidad": incidente.severidad,
        "comando_simulado": accion.comando_simulado.format(
            servicio=incidente.servicio, entorno=incidente.entorno, incidente=incidente.id
        ),
        "simulada": True,
    }
    if accion.modifica_servicio:
        return EvaluacionRiesgo(
            regla="R4",
            nivel="critico",
            requiere_aprobacion=True,
            motivo=(
                f"'{accion.id}' modifica el servicio {incidente.servicio} en {incidente.entorno} "
                f"(incidente {incidente.severidad}): requiere aprobación humana"
            ),
            propuesta=propuesta,
        )
    return EvaluacionRiesgo(
        regla="R5",
        nivel="bajo",
        requiere_aprobacion=False,
        motivo=f"'{accion.id}' no modifica el servicio: se ejecuta sin aprobación",
        propuesta=propuesta,
    )


class AccionNoAutorizada(RuntimeError):
    """Se intentó ejecutar una acción sin propuesta, sin una aprobación válida o distinta de la que se aprobó."""


def verificar_autorizacion(
    riesgo: Mapping[str, Any],
    solicitud: SolicitudTarea,
    incidente: Incidente | None,
    diagnostico_resultado: Mapping[str, Any],
    propuesta_aprobada: Mapping[str, Any] | None,
    decision: DecisionRegistrada | None,
) -> EvaluacionRiesgo:
    """Control previo a TODA ejecución (falla cerrada). Recalcula la evaluación con los datos verificados (pedido,
    catálogo, registro vigente del incidente y resultado del validador) y exige que coincida con la guardada; si la
    acción es crítica, exige además una decisión humana con `aprobado: true` sobre esa MISMA propuesta. Así, ni un
    checkpoint alterado, ni un registro que cambió durante la espera, ni texto del modelo pueden cambiar el objetivo."""
    guardada = EvaluacionRiesgo.model_validate(riesgo)
    vigente = evaluar_riesgo(
        solicitud, incidente, diagnostico_resultado.get("tipo"), diagnostico_resultado.get("incidentes") or ()
    )
    if guardada.propuesta is None or vigente.propuesta is None:
        raise AccionNoAutorizada("no hay una acción propuesta según la política vigente")
    if vigente != guardada:
        raise AccionNoAutorizada("la acción guardada no coincide con el catálogo y el registro vigentes del incidente")
    if vigente.requiere_aprobacion:
        if not (decision and decision.aprobado is True):
            raise AccionNoAutorizada("la acción es crítica y no tiene una aprobación válida")
        if propuesta_aprobada != vigente.propuesta:
            raise AccionNoAutorizada("la acción a ejecutar no es la que se presentó para aprobar")
    return vigente


# --- Contexto para quien aprueba ---------------------------------------------------------------------------------

# Ids citados, fechas, horas y numeración de pasos ("(1)", o "1." al inicio de una línea): no son cantidades (la hora
# 09:10 no respalda "10 réplicas" y el paso "4." no es un dato).
_IDS = re.compile(
    r"(?m)INC-\d{4}|[\w.\-]+\.(?:md|txt)#\d+|\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?|\b\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\(\d{1,2}\)|^[ \t]*\d{1,2}[.)](?=\s)"
)
_NUMERO = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w])")


def numeros(texto: str) -> set[str]:
    """Cifras de un texto, sin contar las de ids citados, fechas, horas ni la numeración de pasos."""
    return set(_NUMERO.findall(_IDS.sub(" ", texto)))


def cifras_no_verificadas(texto: str, incidente: Incidente) -> list[str]:
    """Cifras del diagnóstico que el registro del incidente no contiene. No prueban un error (pueden ser valores de un
    runbook), pero no deben leerse como hechos del incidente."""
    registro = json.dumps(incidente.model_dump(), ensure_ascii=False)
    return sorted(numeros(texto) - numeros(registro), key=lambda n: (len(n), n))


def contexto_aprobacion(
    evaluacion: EvaluacionRiesgo, incidente: Incidente, diagnostico: dict[str, Any]
) -> dict[str, Any]:
    """Lo que ve quien aprueba: la acción, por qué es crítica, el diagnóstico validado y los hechos del registro."""
    respuesta = str(diagnostico.get("respuesta", ""))
    return {
        "accion_propuesta": evaluacion.propuesta,
        "riesgo": {
            "nivel": evaluacion.nivel,
            "regla": evaluacion.regla,
            "motivo": evaluacion.motivo,
            "politica": evaluacion.politica,
        },
        "diagnostico": {
            "tipo": diagnostico.get("resultado", {}).get("tipo"),
            "causa": diagnostico.get("resultado", {}).get("causa"),
            "fuentes": diagnostico.get("resultado", {}).get("fuentes", []),
            "respuesta": respuesta,
        },
        "hechos_del_incidente": {
            "id": incidente.id,
            "titulo": incidente.titulo,
            "sintomas": incidente.sintomas,
            "evidencia": incidente.evidencia,
            "cambios_recientes": incidente.cambios_recientes,
        },
        "cifras_no_verificadas": cifras_no_verificadas(respuesta, incidente),
        "instrucciones": 'POST /tasks/{job_id}/approve con {"aprobado": true|false, "operador": "..."}',
    }


# --- Ejecución simulada ------------------------------------------------------------------------------------------


class EjecutorAcciones(Protocol):
    async def ejecutar(
        self, job_id: str, propuesta: dict[str, Any], decision: DecisionRegistrada | None
    ) -> dict[str, Any]: ...


def _registro(job_id: str, propuesta: dict[str, Any], decision: DecisionRegistrada | None) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "accion": propuesta["accion"],
        "servicio": propuesta["servicio"],
        "comando_simulado": propuesta["comando_simulado"],
        "aprobado_por": decision.operador if decision else None,
        "ejecutado_en": ahora(),
        "simulada": True,
    }


class EjecutorRedis:
    """Registra el efecto simulado en Redis una sola vez por tarea (`<p>:efecto:<job_id>`) y lo agrega a la bitácora
    `<p>:efectos`. Si ya existía, devuelve el original con `repetido=True` y no agrega nada."""

    def __init__(self, redis: Redis, prefijo: str) -> None:
        self.r = redis
        self.p = prefijo

    def clave(self, job_id: str) -> str:
        return f"{self.p}:efecto:{job_id}"

    @property
    def bitacora(self) -> str:
        return f"{self.p}:efectos"

    async def ejecutar(
        self, job_id: str, propuesta: dict[str, Any], decision: DecisionRegistrada | None
    ) -> dict[str, Any]:
        clave = self.clave(job_id)
        async with self.r.pipeline(transaction=True) as tx:
            while True:
                try:
                    await tx.watch(clave)
                    previo = await tx.get(clave)
                    if previo is not None:
                        return {**json.loads(previo), "repetido": True}
                    registro = _registro(job_id, propuesta, decision)
                    tx.multi()
                    tx.set(clave, json.dumps(registro, ensure_ascii=False))
                    tx.rpush(self.bitacora, json.dumps(registro, ensure_ascii=False))
                    await tx.execute()
                    return {**registro, "repetido": False}
                except WatchError:
                    continue

    async def efecto(self, job_id: str) -> dict[str, Any] | None:
        raw = await self.r.get(self.clave(job_id))
        return None if raw is None else dict(json.loads(raw))


class EjecutorEnMemoria:
    """Mismo contrato que `EjecutorRedis`, sin Redis (tests)."""

    def __init__(self) -> None:
        self.efectos: dict[str, dict[str, Any]] = {}
        self.bitacora: list[dict[str, Any]] = []

    async def ejecutar(
        self, job_id: str, propuesta: dict[str, Any], decision: DecisionRegistrada | None
    ) -> dict[str, Any]:
        if job_id in self.efectos:
            return {**self.efectos[job_id], "repetido": True}
        registro = _registro(job_id, propuesta, decision)
        self.efectos[job_id] = registro
        self.bitacora.append(registro)
        return {**registro, "repetido": False}
