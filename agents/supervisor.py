"""Supervisor: enrutador inteligente. Lee el estado, decide a quién delegar y cuándo terminar.

La decisión la toma un modelo con salida estructurada (`DecisionSupervisor`, destino `Literal`). Las reglas de
`destinos_admisibles` son deterministas y no dependen del prompt: el modelo elige entre los destinos admisibles y,
si propone otro (o no devuelve una decisión válida), se aplica la regla y se registra por qué (`regla` y `causa`).
Si el único destino admisible es `cierre`, no se consulta al modelo: no hay nada que decidir.

Reglas (terminación explícita):
- `sintetizador` solo con un diagnóstico aprobado por el validador sobre la investigación actual.
- `analista` solo con evidencia reunida; no si el diagnóstico vigente ya fue aprobado; no si el analista ya declaró
  insuficiente esta misma evidencia (nada cambió desde entonces).
- `investigador` no si la última ronda no aportó evidencia nueva (estancamiento); después de un diagnóstico
  insuficiente, una sola ronda dirigida a lo que falta.
- Con dos diagnósticos insuficientes en la consulta no queda progreso posible: solo `cierre`.
- Topes por consulta: 3 investigaciones, 3 análisis, 6 delegaciones, 2 fallos por especialista; pasos del grafo; y
  las solicitudes al LLM que le quedan a la ejecución (cada delegación necesita su costo máximo más una decisión).
- `cierre` termina sin diagnóstico validado (nunca como éxito). No se admite mientras haya evidencia que el analista
  no evaluó y el análisis sea posible: la insuficiencia la declara el especialista. En cualquier otro caso se admite.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from errors import StructuredOutputError
from extraction.chain import parse_structured_result
from state import (
    ArtefactoDiagnostico,
    CausaRegla,
    DecisionRegistrada,
    DecisionSupervisor,
    Destino,
    Validacion,
    diagnostico_vigente,
    investigacion_vigente,
    leer,
    validacion_vigente,
)

from . import analysis, research
from .react import reintentando

MAX_INVESTIGACIONES = 3
MAX_ANALISIS = 3
MAX_DELEGACIONES = 6
MAX_FALLOS_POR_ESPECIALISTA = 2
MAX_DIAGNOSTICOS_INSUFICIENTES = 2
# Pasos del grafo que necesita, después del supervisor, el camino más largo hasta terminar con éxito:
# analista -> validador -> supervisor -> sintetizador, más el super-step de margen de LangGraph.
PASOS_PARA_DELEGAR = 5
# Solicitudes al LLM que puede usar cada destino (sin reintentos), más la decisión siguiente del supervisor.
COSTO: dict[Destino, int] = {
    "investigador": research.MAX_LLAMADAS_MODELO + 1,
    "analista": analysis.MAX_LLAMADAS_MODELO + 1,
    "sintetizador": 1,
    "cierre": 0,
}
ORDEN: tuple[Destino, ...] = ("investigador", "analista", "sintetizador", "cierre")

INSTRUCCIONES = (
    "Eres el SUPERVISOR de un equipo de respuesta a incidentes DevOps. No investigas ni diagnosticas: decides quién "
    "trabaja a continuación, según el estado.\n"
    "Especialistas:\n"
    "- investigador: reúne hechos de incidentes y fragmentos de runbooks (herramientas de solo lectura).\n"
    "- analista: con la investigación, produce un diagnóstico (observaciones literales, hipótesis, pasos citados).\n"
    "- sintetizador: redacta la respuesta final a partir de un diagnóstico APROBADO por el validador.\n"
    "- cierre: termina sin diagnóstico validado, explicando qué falta.\n"
    "Criterios:\n"
    "1. Elige SOLO entre los destinos admisibles que se listan.\n"
    "2. Si la validación rechazó el diagnóstico, decide si se corrige con el analista (problemas de redacción, de "
    "citas o de respaldo) o si hace falta más evidencia del investigador (faltan incidentes o runbooks).\n"
    "3. Si el analista dice que la evidencia no alcanza, pide al investigador una búsqueda distinta y concreta de lo "
    "que falta solo si es razonable que los runbooks lo cubran; si los fragmentos encontrados no tratan el problema "
    "(baja similitud o temas ajenos), elige cierre.\n"
    "4. En `instruccion`, di al especialista qué hacer en concreto (ids, síntomas o errores exactos a buscar, "
    "problemas a corregir). No inventes datos.\n"
    "5. Responde en español: `motivo` en una o dos oraciones e `instruccion` en pocas oraciones."
)


@dataclass(frozen=True)
class Bloqueo:
    causa: CausaRegla
    motivo: str


def _usos(decisiones: list[dict[str, Any]]) -> Counter[str]:
    return Counter(d["destino"] for d in decisiones)


def fallos(estado: dict[str, Any]) -> Counter[str]:
    """Delegaciones de esta consulta que terminaron sin un artefacto válido, por especialista."""
    return Counter(
        c["agente"]
        for c in estado.get("contribuciones", [])
        if c["consulta_id"] == estado["consulta_id"] and c["estado"] == "fallo"
    )


def ultimo_diagnostico(estado: dict[str, Any]) -> ArtefactoDiagnostico | None:
    """El último diagnóstico de esta consulta, aunque esté desactualizado."""
    artefacto = leer(estado, "diagnostico", ArtefactoDiagnostico)
    return artefacto if artefacto and artefacto.consulta_id == estado["consulta_id"] else None


def bloqueos(estado: dict[str, Any], restantes: int | None = None) -> dict[Destino, Bloqueo | None]:
    """Para cada destino, None si es admisible o el bloqueo (causa y motivo) que lo impide."""
    usos = _usos(estado.get("decisiones", []))
    delegaciones = usos["investigador"] + usos["analista"]
    investigacion = investigacion_vigente(estado)
    diagnostico = diagnostico_vigente(estado)
    validacion = validacion_vigente(estado)
    ultimo = ultimo_diagnostico(estado)
    insuficiente = ultimo is not None and not ultimo.diagnostico.evidencia_suficiente
    fallidos = fallos(estado)
    resultado: dict[Destino, Bloqueo | None] = {"cierre": None}
    if estado["remaining_steps"] < PASOS_PARA_DELEGAR:
        pasos = Bloqueo("pasos", "no quedan pasos del grafo")
        return {"investigador": pasos, "analista": pasos, "sintetizador": pasos, "cierre": None}
    tope = Bloqueo("tope", "se alcanzó el máximo de delegaciones") if delegaciones >= MAX_DELEGACIONES else None
    agotada = (
        Bloqueo("sin_progreso", "el analista ya declaró dos veces que la evidencia no alcanza")
        if ultimo and ultimo.insuficientes_en_la_consulta >= MAX_DIAGNOSTICOS_INSUFICIENTES
        else None
    )

    if tope or agotada:
        resultado["investigador"] = tope or agotada
    elif usos["investigador"] >= MAX_INVESTIGACIONES:
        resultado["investigador"] = Bloqueo("tope", "se alcanzó el máximo de investigaciones")
    elif fallidos["investigador"] >= MAX_FALLOS_POR_ESPECIALISTA:
        resultado["investigador"] = Bloqueo("tope", "el investigador falló demasiadas veces")
    elif investigacion and investigacion.version > 1 and investigacion.nuevos_en_ultima_ronda == 0:
        resultado["investigador"] = Bloqueo("sin_progreso", "la última investigación no aportó evidencia nueva")
    elif insuficiente and ultimo and investigacion and investigacion.version > ultimo.basado_en_investigacion:
        resultado["investigador"] = Bloqueo(
            "sin_progreso", "ya se hizo la búsqueda adicional después del diagnóstico insuficiente: falta analizarla"
        )
    else:
        resultado["investigador"] = None

    if tope or agotada:
        resultado["analista"] = tope or agotada
    elif not investigacion or not investigacion.tiene_evidencia:
        resultado["analista"] = Bloqueo("no_admisible", "no hay evidencia reunida")
    elif usos["analista"] >= MAX_ANALISIS:
        resultado["analista"] = Bloqueo("tope", "se alcanzó el máximo de análisis")
    elif fallidos["analista"] >= MAX_FALLOS_POR_ESPECIALISTA:
        resultado["analista"] = Bloqueo("tope", "el analista falló demasiadas veces")
    elif validacion and validacion.aprobado:
        resultado["analista"] = Bloqueo("no_admisible", "el diagnóstico vigente ya está aprobado")
    elif insuficiente and ultimo and not _evidencia_nueva_desde(investigacion, ultimo.basado_en_investigacion):
        resultado["analista"] = Bloqueo(
            "sin_progreso", "la evidencia no cambió desde que el analista la declaró insuficiente"
        )
    else:
        resultado["analista"] = None

    if validacion and validacion.aprobado and diagnostico:
        resultado["sintetizador"] = None
    else:
        resultado["sintetizador"] = Bloqueo(
            "no_admisible", "no hay un diagnóstico aprobado sobre la investigación actual"
        )

    if restantes is not None:  # el presupuesto de solicitudes de la ejecución
        for destino in ("investigador", "analista", "sintetizador"):
            if resultado[destino] is None and restantes < COSTO[destino]:
                resultado[destino] = Bloqueo(
                    "presupuesto", f"quedan {restantes} solicitudes al LLM y {destino} puede necesitar {COSTO[destino]}"
                )

    # Cerrar por falta de evidencia es una conclusión del analista, no del supervisor: mientras haya evidencia que el
    # analista no evaluó y el análisis sea posible, `cierre` no se admite. Si el análisis no es posible (topes,
    # presupuesto, pasos), `cierre` vuelve a ser admisible: la terminación no depende de esta regla.
    if resultado["analista"] is None and investigacion and investigacion.tiene_evidencia and diagnostico is None:
        resultado["cierre"] = Bloqueo(
            "no_admisible", "hay evidencia reunida que el analista todavía no evaluó: la suficiencia la juzga él"
        )
    return {d: resultado[d] for d in ORDEN}


def _evidencia_nueva_desde(investigacion: Any, version: int) -> bool:
    return any(i.ronda > version for i in investigacion.incidentes) or any(
        f.ronda > version for f in investigacion.fragmentos
    )


def destinos_admisibles(estado: dict[str, Any], restantes: int | None = None) -> dict[Destino, str | None]:
    """Para cada destino, None si es admisible o el motivo por el que no lo es."""
    return {d: (b.motivo if b else None) for d, b in bloqueos(estado, restantes).items()}


def destino_por_regla(bloqueados: dict[Destino, Bloqueo | None], estado: dict[str, Any]) -> Destino:
    """Siguiente paso natural cuando la propuesta del modelo no es admisible o no hay propuesta."""
    if bloqueados["sintetizador"] is None:
        return "sintetizador"
    investigacion = investigacion_vigente(estado)
    if bloqueados["investigador"] is None and (investigacion is None or not investigacion.tiene_evidencia):
        return "investigador"
    if bloqueados["analista"] is None and diagnostico_vigente(estado) is None:
        return "analista"
    return "cierre"


def causa_del_cierre(bloqueados: dict[Destino, Bloqueo | None]) -> CausaRegla:
    """Por qué solo queda `cierre`: la causa más específica entre los bloqueos de los demás destinos."""
    causas = {b.causa for d, b in bloqueados.items() if d != "cierre" and b}
    for causa in ("presupuesto", "pasos", "tope", "sin_progreso"):
        if causa in causas:
            return causa
    return "no_admisible"


def describir_estado(estado: dict[str, Any], admisibles: dict[Destino, str | None], restantes: int | None) -> str:
    """Lo que ve el supervisor: un resumen del estado, sin textos completos de la evidencia."""
    usos = _usos(estado.get("decisiones", []))
    investigacion = investigacion_vigente(estado)
    diagnostico = diagnostico_vigente(estado)
    ultimo = ultimo_diagnostico(estado)
    validacion = leer(estado, "validacion", Validacion)
    lineas = [
        f"Consulta: {estado['consulta']}",
        f"Delegaciones: investigador {usos['investigador']}/{MAX_INVESTIGACIONES}, analista "
        f"{usos['analista']}/{MAX_ANALISIS}, total {usos['investigador'] + usos['analista']}/{MAX_DELEGACIONES}"
        + (f"; solicitudes al LLM restantes: {restantes}" if restantes is not None else ""),
    ]
    if investigacion:
        rondas = {i.incidente.id: i.ronda for i in investigacion.incidentes}
        relacionados = {r for i in investigacion.incidentes for r in i.incidente.incidentes_relacionados}
        lineas += [
            f"Investigación v{investigacion.version} (aportó {investigacion.nuevos_en_ultima_ronda} elemento(s) "
            "nuevos en la última ronda):",
            "- incidentes: "
            + (", ".join(f"{k} (ronda {v})" for k, v in rondas.items()) or "ninguno")
            + "; relacionados no consultados: "
            + (", ".join(sorted(relacionados - set(rondas))) or "ninguno"),
            "- fragmentos de runbooks (similitud, búsqueda): "
            + (
                "; ".join(
                    f"{f.id} ({f.similitud if f.similitud is not None else '-'}, «{f.consulta[:60]}», ronda {f.ronda})"
                    for f in investigacion.fragmentos
                )
                or "ninguno"
            ),
            "- pendientes: " + ("; ".join(investigacion.pendientes) or "ninguno"),
        ]
    else:
        lineas.append("Investigación: todavía no hay.")
    if diagnostico:
        d = diagnostico.diagnostico
        lineas.append(
            f"Diagnóstico v{diagnostico.version} (sobre la investigación v{diagnostico.basado_en_investigacion}): "
            f"{len(d.observaciones)} observaciones, {len(d.hipotesis)} hipótesis, {len(d.pasos)} pasos; evidencia "
            f"suficiente según el analista: {'sí' if d.evidencia_suficiente else 'no'}"
            + (f"; faltantes: {'; '.join(d.faltantes)}" if d.faltantes else "")
        )
    elif ultimo:
        lineas.append(
            f"Diagnóstico vigente: no hay (el v{ultimo.version} se basó en la investigación "
            f"v{ultimo.basado_en_investigacion}, que ya cambió)."
        )
    else:
        lineas.append("Diagnóstico vigente: no hay.")
    if ultimo and ultimo.insuficientes_en_la_consulta:
        lineas.append(
            f"Diagnósticos con evidencia insuficiente en esta consulta: {ultimo.insuficientes_en_la_consulta}"
            f"/{MAX_DIAGNOSTICOS_INSUFICIENTES}"
        )
    if validacion and diagnostico and validacion.diagnostico_version == diagnostico.version:
        estado_v = "APROBADO" if validacion.aprobado else "RECHAZADO: " + "; ".join(validacion.problemas)
        lineas.append(f"Validación del diagnóstico v{validacion.diagnostico_version}: {estado_v}")
    fallidos = fallos(estado)
    if fallidos:
        lineas.append("Delegaciones fallidas: " + ", ".join(f"{k} {v}" for k, v in fallidos.items()))
    for d in estado.get("decisiones", []):
        lineas.append(f"Decisión {d['numero']}: {d['destino']} ({d['motivo'][:120]})")
    lineas.append(
        "Destinos admisibles ahora: "
        + ", ".join(d for d, motivo in admisibles.items() if motivo is None)
        + ". No admisibles: "
        + ("; ".join(f"{d} ({m})" for d, m in admisibles.items() if m) or "ninguno")
    )
    return "\n".join(lineas)


async def decidir(
    model: BaseChatModel,
    estado: dict[str, Any],
    config: RunnableConfig,
    *,
    restantes: int | None = None,
    max_attempts: int = 2,
    secret: str | None = None,
    wait_max_s: float = 8.0,
) -> DecisionRegistrada:
    """Pide la decisión al modelo y aplica las reglas. Nunca devuelve un destino no admisible."""
    bloqueados = bloqueos(estado, restantes)
    admisibles = {d: (b.motivo if b else None) for d, b in bloqueados.items()}
    numero = len(estado.get("decisiones", [])) + 1
    if all(b is not None for d, b in bloqueados.items() if d != "cierre"):
        # Solo queda cerrar: no se consulta al modelo (no hay nada que decidir y no se gasta una solicitud).
        motivo = "; ".join(f"{d}: {b.motivo}" for d, b in bloqueados.items() if b)
        return DecisionRegistrada(
            numero=numero,
            propuesta=None,
            motivo=motivo,
            instruccion="",
            destino="cierre",
            regla="solo cierre es admisible",
            causa=causa_del_cierre(bloqueados),
        )
    cadena = model.with_structured_output(DecisionSupervisor, include_raw=True) | RunnableLambda(
        lambda r: parse_structured_result(r, DecisionSupervisor)
    )
    mensajes = [SystemMessage(INSTRUCCIONES), HumanMessage(describir_estado(estado, admisibles, restantes))]
    try:
        propuesta: DecisionSupervisor = await reintentando(
            cadena, max_attempts=max_attempts, secret=secret, wait_max_s=wait_max_s, agente="supervisor"
        ).ainvoke(mensajes, config)
    except StructuredOutputError as exc:
        # Sin una decisión válida no se arriesga un éxito: se cierra (la respuesta lo dice).
        return DecisionRegistrada(
            numero=numero,
            propuesta=None,
            motivo=f"el supervisor no devolvió una decisión válida ({exc.kind})",
            instruccion="",
            destino="cierre",
            regla="decisión inválida: cierre sin diagnóstico",
            causa="decision_invalida",
        )
    destino: Destino = propuesta.siguiente
    regla, causa = None, None
    bloqueo = bloqueados[destino]
    if bloqueo is not None:
        destino = destino_por_regla(bloqueados, estado)
        regla = f"{propuesta.siguiente} no admisible ({bloqueo.motivo}): se aplica {destino}"
        causa = causa_del_cierre(bloqueados) if destino == "cierre" else bloqueo.causa
    return DecisionRegistrada(
        numero=numero,
        propuesta=propuesta.siguiente,
        motivo=propuesta.motivo,
        instruccion=propuesta.instruccion,
        destino=destino,
        regla=regla,
        causa=causa,
    )


def resumen(decision: DecisionRegistrada) -> str:
    texto = f"decisión {decision.numero}: {decision.destino} — {decision.motivo}"
    return texto + (f" [regla: {decision.regla}]" if decision.regla else "")
