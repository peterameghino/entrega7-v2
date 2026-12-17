"""Orquestador multi-agente (Módulo 6): grafo, subgrafos, herramientas, validación y SQLite reales; el modelo está
SIMULADO (`tests/orquestador_fakes.py`). Sin claves ni LLM.
"""

import json
import os
import subprocess
import sys
import textwrap
import typing
from pathlib import Path
from typing import Any, get_args, get_type_hints

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import MessagesState

import orquestador as cli
from agent import abrir_checkpointer, build_tools, cargar_incidentes
from agents import analysis, research, supervisor
from agents.runtime import MENSAJE_FALLO, MENSAJE_INTERRUMPIDA, Orquestador, leer_hilo
from agents.synthesis import MENSAJE_SIN_DIAGNOSTICO
from agents.validation import validar
from errors import InvalidInputError, KnowledgeBaseError, LLMAuthenticationError
from graph import RECURSION_LIMIT, ViolacionDePropiedad, build_graph, con_propiedad, rutear
from state import (
    PROPIEDAD,
    ArtefactoDiagnostico,
    ArtefactoInvestigacion,
    Diagnostico,
    EstadoOrquestador,
    FragmentoAtribuido,
    IncidenteAtribuido,
    diagnostico_vigente,
    investigacion_vigente,
)
from tests.orquestador_fakes import (
    KV,
    READY,
    ModeloGuionado,
    RetrieverSimulado,
    admisibles,
    analista_razonable,
    decision,
    diagnostico_desde,
    equipo,
    llamada,
    pedido_humano,
    sintesis,
    supervisor_razonable,
)

PREGUNTA = "Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos a seguir, con referencias."
INCIDENTES = cargar_incidentes()


async def correr(
    tmp_path: Path,
    politica: Any,
    pregunta: str | None = PREGUNTA,
    *,
    thread: str = "t",
    retriever: Any = None,
    recursion_limit: int = RECURSION_LIMIT,
    reanudar: bool = False,
) -> tuple[dict[str, Any], ModeloGuionado]:
    modelo = ModeloGuionado(politica=politica)
    tools = build_tools(retriever or RetrieverSimulado(), INCIDENTES)
    async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
        grafo = build_graph(modelo, tools, saver, wait_max_s=0)
        traza = await Orquestador(grafo, recursion_limit=recursion_limit).consultar(pregunta, thread, reanudar=reanudar)
    return traza, modelo


def destinos(traza: dict[str, Any]) -> list[str]:
    return [d["destino"] for d in traza["decisiones"]]


def aportes(traza: dict[str, Any], agente: str) -> list[dict[str, Any]]:
    return [c for c in traza["contribuciones"] if c["agente"] == agente]


def investigacion(**cambios: Any) -> ArtefactoInvestigacion:
    base: dict[str, Any] = {
        "consulta_id": "c1",
        "version": 1,
        "incidentes": [
            IncidenteAtribuido(ronda=1, incidente=INCIDENTES["INC-1042"]),
            IncidenteAtribuido(ronda=1, incidente=INCIDENTES["INC-1038"]),
        ],
        "fragmentos": [
            FragmentoAtribuido(
                ronda=1, consulta="q", **KV.model_dump(include={"id", "documento", "texto", "similitud"})
            )
        ],
        "nuevos_en_ultima_ronda": 3,
    }
    return ArtefactoInvestigacion(**(base | cambios))


def diagnostico(inv: ArtefactoInvestigacion | None = None, version: int = 1, **cambios: Any) -> ArtefactoDiagnostico:
    inv = inv or investigacion()
    datos = {
        "observaciones": [
            {"texto": INCIDENTES["INC-1042"].evidencia[1], "fuente": "INC-1042"},
            {"texto": INCIDENTES["INC-1038"].evidencia[0], "fuente": "INC-1038"},
        ],
        "hipotesis": [
            {"texto": "Probablemente falta el rol de lectura.", "fuentes": ["INC-1038", KV.id], "confianza": "media"}
        ],
        "pasos": [{"texto": "Asignar el rol mínimo necesario.", "fuente": KV.id}],
        "limitaciones": ["No confirma qué identidad usa cada réplica."],
        "evidencia_suficiente": True,
    } | cambios
    return ArtefactoDiagnostico(
        consulta_id="c1", version=version, basado_en_investigacion=inv.version, diagnostico=Diagnostico(**datos)
    )


# --- Estructura del grafo ------------------------------------------------------------------------------------------


def test_graph_is_hierarchical_with_literal_routing():
    grafo = build_graph(ModeloGuionado(politica=equipo()), build_tools(RetrieverSimulado(), INCIDENTES))
    dibujo = grafo.get_graph()
    aristas = {(e.source, e.target, e.conditional) for e in dibujo.edges}
    assert set(dibujo.nodes) == {
        "__start__", "supervisor", "investigador", "analista", "validador", "sintetizador", "cierre", "__end__",
    }  # fmt: skip
    assert ("__start__", "supervisor", False) in aristas
    assert {(t, c) for s, t, c in aristas if s == "supervisor"} == {
        ("investigador", True), ("analista", True), ("sintetizador", True), ("cierre", True),
    }  # fmt: skip
    # Los especialistas devuelven el control al supervisor; el analista pasa antes por el validador.
    assert ("investigador", "supervisor", False) in aristas and ("validador", "supervisor", False) in aristas
    assert {t for s, t, _ in aristas if s == "analista"} == {"validador", "supervisor"}
    # Solo la síntesis y el cierre terminan: no hay un camino a END que saltee al validador.
    assert {s for s, t, _ in aristas if t == "__end__"} == {"sintetizador", "cierre"}
    assert {s for s, t, _ in aristas if t == "sintetizador"} == {"supervisor"}


def test_state_extends_messages_state_and_routes_are_literals():
    assert MessagesState in EstadoOrquestador.__orig_bases__  # type: ignore[attr-defined]
    hints = get_type_hints(EstadoOrquestador, include_extras=True)
    assert "messages" in hints and "contribuciones" in hints
    retorno = get_type_hints(rutear)["return"]
    assert typing.get_origin(retorno) is typing.Literal
    assert set(get_args(retorno)) == {"investigador", "analista", "sintetizador", "cierre"}
    assert set(get_args(get_type_hints(supervisor.DecisionSupervisor)["siguiente"])) == set(get_args(retorno))


# --- Delegación completa -------------------------------------------------------------------------------------------


async def test_request_needing_both_specialists_ends_validated(tmp_path):
    traza, modelo = await correr(tmp_path, equipo())
    assert traza["ruta"] == [
        "supervisor", "investigador", "supervisor", "analista", "validador", "supervisor", "sintetizador",
    ]  # fmt: skip
    assert destinos(traza) == ["investigador", "analista", "sintetizador"]
    assert all(d["regla"] is None and d["propuesta"] == d["destino"] for d in traza["decisiones"])
    assert traza["resultado"]["tipo"] == "validada"
    agentes = [c["agente"] for c in traza["contribuciones"]]
    assert {"supervisor", "investigador", "analista", "validador", "sintetizador"} <= set(agentes)
    # Herramientas funcionales de cada especialista, con resultados reales.
    inv = next(p["investigacion"] for p in traza["pasos"] if "investigacion" in p)
    assert [c["herramienta"] for c in inv["llamadas"]][:2] == ["obtener_incidente", "obtener_incidente"]
    assert "buscar_runbooks" in [c["herramienta"] for c in inv["llamadas"]]
    assert all(c["estado"] == "ok" for c in inv["llamadas"])
    diag = next(p["diagnostico"] for p in traza["pasos"] if "diagnostico" in p)
    assert [(c["herramienta"], c["estado"]) for c in diag["llamadas"]] == [
        ("cronologia", "ok"), ("verificar_cita", "ok"), ("entregar_diagnostico", "ok"),
    ]  # fmt: skip
    for seccion in ("## Hechos", "## Hipótesis", "## Pasos", "## Limitaciones"):
        assert seccion in traza["respuesta"]
    # Cada agente recibe solo sus herramientas; el analista está obligado a usar una herramienta en cada paso.
    enlaces = {tuple(e["herramientas"]): e["tool_choice"] for e in modelo.enlaces}
    assert enlaces[("obtener_incidente", "buscar_runbooks")] is None
    choices = {e["tool_choice"] for e in modelo.enlaces if "entregar_diagnostico" in e["herramientas"]}
    assert choices == {"any", "entregar_diagnostico"}  # la última llamada del analista obliga a entregar
    assert enlaces[("DecisionSupervisor",)] == "any" and enlaces[("Sintesis",)] == "any"


async def test_each_agent_receives_only_its_context(tmp_path):
    _, modelo = await correr(tmp_path, equipo())
    por_rol: dict[str, list[Any]] = {}
    for rol, mensajes in modelo.recibidos:
        por_rol.setdefault(rol, []).append(mensajes)
    primero_inv = por_rol["investigador"][0]
    assert [type(m).__name__ for m in primero_inv] == ["SystemMessage", "HumanMessage"]
    assert "Instrucción del supervisor" in str(primero_inv[1].content)
    for mensajes in por_rol["analista"]:  # no ve el razonamiento ni las llamadas del investigador
        assert not any(
            isinstance(m, ToolMessage) and m.name in ("obtener_incidente", "buscar_runbooks") for m in mensajes
        )
        assert sum(isinstance(m, HumanMessage) for m in mensajes) == 1
    for mensajes in por_rol["supervisor"]:  # resumen del estado, sin textos completos de la evidencia
        assert len(mensajes) == 2 and KV.texto[:60] not in str(mensajes[1].content)
    for mensajes in por_rol["sintetizador"]:
        assert "Diagnóstico validado" in str(mensajes[1].content) and len(mensajes) == 2


# --- Refinamiento --------------------------------------------------------------------------------------------------


async def test_rejected_diagnosis_is_refined_by_the_analyst(tmp_path):
    entregas = {"n": 0}

    def analista(messages):
        respuesta = analista_razonable(messages, parafrasear=entregas["n"] == 0)
        entregas["n"] += any(c["name"] == "entregar_diagnostico" for c in respuesta.tool_calls)
        return respuesta

    traza, modelo = await correr(tmp_path, equipo(analista=analista))
    assert destinos(traza) == ["investigador", "analista", "analista", "sintetizador"]
    # El analista recibe los problemas exactos del validador en el refinamiento (no solo la paráfrasis del supervisor).
    pedidos = [str(m[1].content) for rol, m in modelo.recibidos if rol == "analista"]
    assert "RECHAZADO" not in pedidos[0]
    assert "Tu diagnóstico anterior fue RECHAZADO" in pedidos[-1] and "no es una frase literal" in pedidos[-1]
    validaciones = next(p for p in traza["pasos"] if "validacion" in p)["validacion"]
    assert not validaciones["aprobado"] and "no es una frase literal" in validaciones["problemas"][0]
    assert [c["estado"] for c in aportes(traza, "validador")] == ["rechazado", "ok"]
    assert [c["version"] for c in aportes(traza, "analista")] == [1, 2]
    assert traza["resultado"]["tipo"] == "validada" and traza["resultado"]["diagnostico_version"] == 2
    supervisor_vio = traza["decisiones"][2]
    assert supervisor_vio["destino"] == "analista" and supervisor_vio["propuesta"] == "analista"


async def test_insufficient_evidence_triggers_more_research_and_invalidates_the_old_diagnosis(tmp_path):
    """El analista pide más evidencia; la segunda ronda la suma y el diagnóstico viejo queda desactualizado."""

    def investigador(messages):
        pedido = pedido_humano(messages)
        vistos = [m for m in messages if isinstance(m, ToolMessage)]
        if "Ya reunido" not in pedido:  # ronda 1: solo el incidente
            return llamada("obtener_incidente", incidente_id="INC-1042") if not vistos else AIMessage("Solo INC-1042.")
        if not vistos:  # ronda 2: lo que pidió el supervisor
            return llamada("buscar_runbooks", consulta="readiness 503", limite=2)
        return AIMessage("Agregué el runbook de readiness.")

    def supervisor_(messages):  # analiza antes de seguir el incidente relacionado
        estado = pedido_humano(messages)
        if "Diagnóstico vigente: no hay" in estado and "analista" in admisibles(messages):
            return decision("analista", "analizar lo reunido")
        return supervisor_razonable(messages)

    traza, _ = await correr(tmp_path, equipo(investigador=investigador, supervisor=supervisor_))
    assert destinos(traza) == ["investigador", "analista", "investigador", "analista", "sintetizador"]
    primer_diag = next(p for p in traza["pasos"] if "diagnostico" in p)["diagnostico"]
    assert primer_diag["evidencia_suficiente"] is False and primer_diag["faltantes"]
    rondas = [p["investigacion"] for p in traza["pasos"] if "investigacion" in p]
    assert [r["version"] for r in rondas] == [1, 2]
    assert rondas[1]["fragmentos"] == [READY.id] and rondas[1]["incidentes"] == ["INC-1042"]
    assert traza["resultado"] == traza["resultado"] | {"tipo": "validada", "investigacion_version": 2}


def test_stale_diagnosis_and_foreign_artifacts_are_not_current():
    inv1 = investigacion()
    diag = diagnostico(inv1)
    estado = {
        "consulta_id": "c1",
        "investigacion": inv1.model_dump(mode="json"),
        "diagnostico": diag.model_dump(mode="json"),
    }
    assert diagnostico_vigente(estado) is not None
    estado["investigacion"] = investigacion(version=2).model_dump(mode="json")
    assert diagnostico_vigente(estado) is None  # se basó en la v1
    assert "desactualizado" in validar("c1", PREGUNTA, investigacion(version=2), diag).problemas[0]
    assert investigacion_vigente({**estado, "consulta_id": "c2"}) is None  # de otra consulta


# --- Validación (rúbrica determinista) -----------------------------------------------------------------------------


def test_validator_approves_only_grounded_sufficient_diagnoses():
    inv = investigacion()
    assert validar("c1", PREGUNTA, inv, diagnostico(inv)).aprobado
    casos = {
        "observación 1: no es una frase literal": {
            "observaciones": [{"texto": "config-sync no tiene permisos sobre el vault", "fuente": "INC-1038"}]
        },
        "observación 1: cita INC-1051": {
            "observaciones": [{"texto": "FATAL: sorry, too many clients", "fuente": "INC-1051"}]
        },
        "hipótesis 1: cita fuentes que la investigación no obtuvo": {
            "hipotesis": [
                {"texto": "Probablemente es la red.", "fuentes": ["dns-coredns-fallas.md#0"], "confianza": "baja"}
            ]
        },
        "hipótesis 1: afirma un cambio": {
            "hipotesis": [
                {"texto": "Le revocaron el rol a la identidad.", "fuentes": ["INC-1038"], "confianza": "alta"}
            ]
        },
        "paso 1: el comando": {"pasos": [{"texto": "Ejecutar `az keyvault purge --name kv`.", "fuente": KV.id}]},
        "paso 1: cita INC-1038": {"pasos": [{"texto": "Revisar el incidente.", "fuente": "aks-readiness-probe.md#0"}]},
        "no declara limitaciones": {"limitaciones": []},
        "la evidencia no alcanza": {"evidencia_suficiente": False, "faltantes": ["Falta el runbook de la causa."]},
    }
    for esperado, cambios in casos.items():
        resultado = validar("c1", PREGUNTA, inv, diagnostico(inv, **cambios))
        assert not resultado.aprobado
        assert any(esperado.split(":")[0] in p for p in resultado.problemas), (esperado, resultado.problemas)
    # La consulta nombra INC-1042: un diagnóstico que no lo usa no se aprueba.
    assert any("INC-1042" in p for p in validar("c1", PREGUNTA, inv, diagnostico(inv)).problemas) is False
    sin_1042 = investigacion(incidentes=[IncidenteAtribuido(ronda=1, incidente=INCIDENTES["INC-1038"])])
    assert (
        "la consulta pide INC-1042 y la investigación no lo obtuvo"
        in validar("c1", PREGUNTA, sin_1042, diagnostico(sin_1042)).problemas
    )


def test_diagnosis_contract_rejects_contradictions():
    with pytest.raises(ValueError, match="evidencia_suficiente exige"):
        Diagnostico(observaciones=[], evidencia_suficiente=True)
    with pytest.raises(ValueError, match="faltantes"):
        Diagnostico(evidencia_suficiente=False)
    with pytest.raises(ValueError):
        Diagnostico.model_validate({"evidencia_suficiente": False, "faltantes": ["x" * 10], "extra": 1})


# --- Terminación y límites -----------------------------------------------------------------------------------------


async def test_insufficient_evidence_ends_without_a_diagnosis_and_bounded(tmp_path):
    """Kafka: los runbooks no lo cubren. Un supervisor insistente igual no puede repetir investigaciones vacías."""
    insistente = lambda m: decision("investigador", "seguir buscando", "Buscar MirrorMaker")  # noqa: E731
    pregunta = "Investigá el incidente INC-1060 y proponé pasos con referencias."
    traza, modelo = await correr(tmp_path, equipo(supervisor=insistente), pregunta)
    assert traza["resultado"]["tipo"] == "evidencia_insuficiente"
    assert traza["respuesta"].startswith(MENSAJE_SIN_DIAGNOSTICO)
    assert "## Pasos" not in traza["respuesta"] and "## Hipótesis" not in traza["respuesta"]
    reglas = [d["regla"] for d in traza["decisiones"] if d["regla"]]
    assert any("no aportó evidencia nueva" in r for r in reglas)
    assert traza["resultado"]["causa"] == "evidencia_insuficiente_declarada"  # cierre de dominio, no un tope
    assert [d["destino"] for d in traza["decisiones"]] == ["investigador", "investigador", "analista", "cierre"]
    assert modelo.llamadas("sintetizador") == 0 and len(modelo.recibidos) <= 12


async def test_insufficient_evidence_closure_with_a_reasonable_supervisor(tmp_path):
    """Ruta esperada del caso C: investigar, analizar (insuficiente), una búsqueda dirigida y, sin evidencia nueva,
    cierre de dominio. No se vuelve a analizar la misma evidencia ni se agota ningún tope."""
    pregunta = "Investigá el incidente INC-1060 hasta la causa y proponé los pasos a seguir, con referencias."
    traza, modelo = await correr(tmp_path, equipo(), pregunta)
    assert [d["destino"] for d in traza["decisiones"]] == ["investigador", "analista", "investigador", "cierre"]
    ultima = traza["decisiones"][-1]
    assert ultima["propuesta"] is None and ultima["causa"] == "sin_progreso"  # solo quedaba cerrar
    assert "la evidencia no cambió desde que el analista la declaró insuficiente" in ultima["motivo"]
    assert traza["resultado"] == traza["resultado"] | {
        "tipo": "evidencia_insuficiente",
        "causa": "evidencia_insuficiente_declarada",
    }
    assert traza["respuesta"].startswith(MENSAJE_SIN_DIAGNOSTICO) and "Qué falta:" in traza["respuesta"]
    assert len(modelo.recibidos) == 10 and "error" not in traza and "presupuesto_agotado" not in traza


async def test_supervisor_cannot_close_before_the_analyst_evaluates_the_evidence(tmp_path):
    """Regresión (versión final, corrida 3): el supervisor cerraba sin que el analista evaluara la evidencia reunida."""

    def apurado(messages):
        return (
            decision("cierre", "no hay runbooks relevantes")
            if "Investigación v" in pedido_humano(messages)
            else (decision("investigador", "falta evidencia", "Consultar INC-1060"))
        )

    pregunta = "Investigá el incidente INC-1060 y proponé pasos con referencias."
    traza, _ = await correr(tmp_path, equipo(supervisor=apurado), pregunta)
    segunda = traza["decisiones"][1]
    assert segunda["propuesta"] == "cierre" and segunda["destino"] == "analista"
    assert "todavía no evaluó" in segunda["regla"]
    assert traza["resultado"] == traza["resultado"] | {
        "tipo": "evidencia_insuficiente",
        "causa": "evidencia_insuficiente_declarada",
    }
    # Evaluada la evidencia, el cierre del supervisor se respeta.
    assert traza["decisiones"][-1]["propuesta"] == "cierre" and traza["decisiones"][-1]["regla"] is None


def test_second_insufficient_diagnosis_leaves_only_closure():
    inv1 = investigacion(fragmentos=[], nuevos_en_ultima_ronda=1)
    insuficiente = {
        "evidencia_suficiente": False,
        "faltantes": ["Falta un runbook de Kafka."],
        "pasos": [],
        "hipotesis": [],
    }
    diag = diagnostico(inv1, **insuficiente).model_copy(update={"insuficientes_en_la_consulta": 2})
    estado = {
        "consulta_id": "c1",
        "consulta": PREGUNTA,
        "investigacion": inv1.model_dump(mode="json"),
        "diagnostico": diag.model_dump(mode="json"),
        "decisiones": [],
        "contribuciones": [],
        "remaining_steps": 20,
    }
    bloqueos = supervisor.bloqueos(estado)
    assert bloqueos["investigador"].causa == bloqueos["analista"].causa == "sin_progreso"
    assert bloqueos["cierre"] is None


async def test_premature_synthesis_is_never_applied(tmp_path):
    apurado = lambda m: decision("sintetizador", "ya está")  # noqa: E731
    traza, _modelo = await correr(tmp_path, equipo(supervisor=apurado))
    assert all(d["propuesta"] == "sintetizador" for d in traza["decisiones"])
    # Las reglas reemplazan la propuesta hasta que existe un diagnóstico aprobado; recién ahí se sintetiza.
    assert destinos(traza) == ["investigador", "analista", "sintetizador"]
    assert traza["decisiones"][0]["regla"].startswith("sintetizador no admisible")
    assert traza["resultado"]["tipo"] == "validada"


async def test_supervisor_loops_are_bounded(tmp_path):
    """El analista siempre parafrasea (rechazado) y el supervisor siempre pide otro análisis: termina por los topes."""
    siempre_analista = lambda m: decision(  # noqa: E731
        "analista"
        if "investigador" not in supervisor_razonable(m).tool_calls[0]["args"]["siguiente"]
        else "investigador",
        "insistir",
    )
    traza, modelo = await correr(
        tmp_path,
        equipo(supervisor=siempre_analista, analista=lambda m: analista_razonable(m, parafrasear=True)),
    )
    assert destinos(traza).count("analista") == supervisor.MAX_ANALISIS
    assert traza["resultado"]["tipo"] == "limite"
    assert "máximo de análisis" in traza["decisiones"][-1]["regla"]
    assert modelo.llamadas("sintetizador") == 0
    assert len(modelo.recibidos) < cli.MAX_LLAMADAS_LLM


async def test_graph_recursion_backstop_closes_the_request(tmp_path):
    traza, _ = await correr(tmp_path, equipo(), recursion_limit=3)
    assert traza["resultado"]["tipo"] in ("limite", "evidencia_insuficiente")
    assert traza["resultado"]["tipo"] != "validada"
    # Con 3 pasos no alcanza para delegar: solo queda cerrar, sin consultar al modelo.
    assert destinos(traza) == ["cierre"] and traza["decisiones"][0]["causa"] == "pasos"
    assert "no quedan pasos" in traza["decisiones"][0]["motivo"] and traza["decisiones"][0]["propuesta"] is None
    assert traza["resultado"] == traza["resultado"] | {"tipo": "limite", "causa": "pasos"}


# --- Fallos: salida inválida, herramientas, proveedor --------------------------------------------------------------


async def test_invalid_supervisor_output_closes_without_success(tmp_path):
    invalida = lambda m: llamada("DecisionSupervisor", siguiente="desplegar", motivo="x")  # noqa: E731
    traza, modelo = await correr(tmp_path, equipo(supervisor=invalida))
    assert modelo.llamadas("supervisor") == 2  # un reintento por salida inválida
    assert traza["decisiones"][0]["propuesta"] is None and traza["decisiones"][0]["destino"] == "cierre"
    assert traza["resultado"] == traza["resultado"] | {"tipo": "fallo", "causa": "decision_invalida"}
    assert traza["decisiones"][0]["causa"] == "decision_invalida" and "invalid_enum" in traza["decisiones"][0]["motivo"]


async def test_a_verbose_but_valid_supervisor_decision_is_accepted(tmp_path):
    """Regresión (versión final, corrida 1): un motivo de ~450 caracteres rechazaba dos veces una decisión válida."""
    largo = "La investigación reunió el incidente y varios fragmentos, pero ninguno trata el problema. " * 5
    detallado = lambda m: decision(supervisor_razonable(m).tool_calls[0]["args"]["siguiente"], largo, largo)  # noqa: E731
    traza, _ = await correr(tmp_path, equipo(supervisor=detallado))
    assert len(largo) > 400 and all(d["propuesta"] is not None for d in traza["decisiones"])
    assert traza["resultado"]["tipo"] == "validada"


async def test_invalid_diagnosis_is_corrected_inside_the_delegation(tmp_path):
    intentos = {"n": 0}

    def analista(messages):
        respuesta = analista_razonable(messages)
        if respuesta.tool_calls[0]["name"] == "entregar_diagnostico" and intentos["n"] == 0:
            intentos["n"] += 1
            return llamada("entregar_diagnostico", evidencia_suficiente=True)  # contradictorio: sin pasos
        return respuesta

    traza, _ = await correr(tmp_path, equipo(analista=analista))
    diag = next(p["diagnostico"] for p in traza["pasos"] if "diagnostico" in p)
    assert [c["estado"] for c in diag["llamadas"] if c["herramienta"] == "entregar_diagnostico"] == ["error", "ok"]
    assert traza["resultado"]["tipo"] == "validada"


async def test_tool_cap_never_blocks_the_analysts_delivery(tmp_path):
    """Regresión (primera corrida real): muchas verificaciones en paralelo agotaban el tope y bloqueaban la entrega."""
    rondas = {"n": 0}

    def ansioso(messages):
        rondas["n"] += 1
        if rondas["n"] == 1:  # 12 verificaciones en paralelo: más que el tope
            pedidas = [llamada("verificar_cita", texto="code ForbiddenByRbac", fuente="INC-1038") for _ in range(12)]
            return AIMessage("", tool_calls=[c for m in pedidas for c in m.tool_calls])
        return llamada("entregar_diagnostico", **diagnostico_desde(pedido_humano(messages)))

    traza, _ = await correr(tmp_path, equipo(analista=ansioso))
    llamadas = next(p["diagnostico"] for p in traza["pasos"] if "diagnostico" in p)["llamadas"]
    codigos = [c["codigo_error"] for c in llamadas if c["herramienta"] == "verificar_cita"]
    assert codigos.count(None) == analysis.MAX_LLAMADAS_HERRAMIENTAS and codigos.count("limite") == 2
    assert (llamadas[-1]["herramienta"], llamadas[-1]["estado"]) == ("entregar_diagnostico", "ok")
    assert traza["resultado"]["tipo"] == "validada"


async def test_analyst_that_never_delivers_is_a_failed_delegation(tmp_path):
    nunca = lambda m: llamada("cronologia")  # noqa: E731
    traza, modelo = await correr(tmp_path, equipo(analista=nunca))
    fallos = [c for c in aportes(traza, "analista") if c["estado"] == "fallo"]
    assert len(fallos) == supervisor.MAX_FALLOS_POR_ESPECIALISTA
    assert "no entregó un diagnóstico válido" in fallos[0]["resumen"]
    assert modelo.llamadas("analista") == analysis.MAX_LLAMADAS_MODELO * len(fallos)
    assert traza["resultado"]["tipo"] != "validada" and "validador" not in traza["ruta"]
    assert "sintetizador" not in traza["ruta"]


async def test_tool_failures_are_recorded_and_prevent_a_validated_answer(tmp_path):
    retriever = RetrieverSimulado(error=KnowledgeBaseError("Ejecutar antes: python ingestar.py"))
    traza, _ = await correr(tmp_path, equipo(), retriever=retriever)
    inv = next(p["investigacion"] for p in traza["pasos"] if "investigacion" in p)
    assert ("buscar_runbooks", "error") in [(c["herramienta"], c["estado"]) for c in inv["llamadas"]]
    assert any("buscar_runbooks falló (base_no_disponible)" in p for p in inv["pendientes"])
    assert traza["resultado"]["tipo"] != "validada" and "ingestar" not in traza["respuesta"]


async def test_unusable_research_output_is_a_failed_delegation(tmp_path):
    vacio = lambda m: AIMessage("")  # noqa: E731
    traza, modelo = await correr(tmp_path, equipo(investigador=vacio))
    assert [c["estado"] for c in aportes(traza, "investigador")] == ["fallo", "fallo"]
    assert "(empty)" in aportes(traza, "investigador")[0]["resumen"]
    assert modelo.llamadas("investigador") == 4  # 2 intentos por delegación
    assert traza["resultado"]["tipo"] == "limite"


async def test_provider_error_closes_the_request_and_is_translated(tmp_path):
    error = LLMAuthenticationError("clave inválida")
    with pytest.raises(LLMAuthenticationError):
        await correr(tmp_path, equipo(analista=lambda m: error))
    async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
        grafo = build_graph(ModeloGuionado(politica=equipo()), build_tools(RetrieverSimulado(), {}), saver)
        hilo = await leer_hilo(grafo, "t")
    assert hilo["mensajes"][-1]["texto"] == MENSAJE_FALLO and hilo["pendiente"] == []
    assert hilo["ultimo_resultado"]["tipo"] == "fallo" and hilo["ultimo_resultado"]["causa"] == "error"


async def test_failure_trace_keeps_partial_progress(tmp_path):
    """Una falla a mitad del analista no pierde lo observado: pasos, eventos (también los del nodo que falló),
    decisiones, aportes y el cierre viajan con la excepción. Sin prompts ni textos completos."""
    llamadas = {"n": 0}

    def analista(messages):
        llamadas["n"] += 1
        if llamadas["n"] == 1:
            return llamada("cronologia")  # progreso parcial dentro del nodo que después falla
        return LLMAuthenticationError("clave inválida")

    with pytest.raises(LLMAuthenticationError) as info:
        await correr(tmp_path, equipo(analista=analista))
    traza = info.value.traza  # type: ignore[attr-defined]
    assert traza["error"] == "LLMAuthenticationError"
    assert traza["ruta"] == ["supervisor", "investigador", "supervisor"]  # nodos terminados
    assert [d["destino"] for d in traza["decisiones"]] == ["investigador", "analista"]
    assert {c["agente"] for c in traza["contribuciones"]} >= {"supervisor", "investigador", "cierre"}
    herramientas = [
        (e["agente"], e["herramienta"], e["estado"]) for e in traza["eventos"] if e["tipo"] == "herramienta"
    ]
    assert ("investigador", "obtener_incidente", "ok") in herramientas
    assert herramientas[-1] == ("analista", "cronologia", "ok")  # dentro del nodo que no llegó a terminar
    assert traza["resultado"] == traza["resultado"] | {"tipo": "fallo", "causa": "error"}
    assert traza["pendiente"] == [] and traza["respuesta"] == MENSAJE_FALLO
    texto = json.dumps(traza, ensure_ascii=False)
    assert KV.texto[:40] not in texto and "Eres el" not in texto  # ni fragmentos completos ni instrucciones


async def test_budget_exhausted_mid_request_is_a_controlled_limit(tmp_path):
    """Si el tope de solicitudes corta una delegación (p. ej. por reintentos), la consulta cierra como límite con su
    traza; no es un error ni se confunde con evidencia insuficiente."""
    from agents.runtime import PresupuestoAgotado

    agotado = lambda m: PresupuestoAgotado("Se alcanzó el máximo de 9 llamadas al LLM por ejecución")  # noqa: E731
    traza, _ = await correr(tmp_path, equipo(analista=agotado))
    assert traza["resultado"] == traza["resultado"] | {"tipo": "limite", "causa": "presupuesto"}
    assert "presupuesto_agotado" in traza and "error" not in traza
    assert traza["ruta"] == ["supervisor", "investigador", "supervisor"] and traza["pendiente"] == []


# --- Propiedad del estado ------------------------------------------------------------------------------------------


async def test_nodes_can_only_write_their_own_fields():
    async def intruso(state, config):
        return {"investigacion": {"consulta_id": "c1"}}

    with pytest.raises(ViolacionDePropiedad, match="analista no puede escribir investigacion"):
        await con_propiedad("analista", intruso)({}, {})

    async def suplantador(state, config):
        return {"contribuciones": [{"agente": "validador"}]}

    with pytest.raises(ViolacionDePropiedad, match="aportes de otro agente"):
        await con_propiedad("analista", suplantador)({}, {})
    assert all("contribuciones" in campos for campos in PROPIEDAD.values())
    assert [a for a, campos in PROPIEDAD.items() if "messages" in campos] == ["sintetizador", "cierre"]


# --- Memoria: reinicio, reanudación, aislamiento, compatibilidad ---------------------------------------------------


async def test_second_request_in_the_thread_starts_with_fresh_working_state(tmp_path):
    await correr(tmp_path, equipo())
    traza, modelo = await correr(tmp_path, equipo(), "Ahora investigá INC-1038 y proponé pasos.")
    assert traza["consulta_id"] == "c2" and traza["mensajes_recuperados"] == 2
    primera_vista = next(m for rol, m in modelo.recibidos if rol == "supervisor")
    assert "Investigación: todavía no hay." in str(primera_vista[1].content)  # la de c1 no se mezcla
    assert all(c["consulta_id"] == "c2" for c in traza["contribuciones"])
    assert traza["mensajes_en_hilo"] == 4


async def test_threads_are_isolated(tmp_path):
    await correr(tmp_path, equipo(), thread="uno")
    traza, modelo = await correr(tmp_path, equipo(), "Investigá INC-1051 y proponé pasos.", thread="dos")
    assert traza["mensajes_recuperados"] == 0 and traza["aportes_recuperados"] == 0
    assert all("INC-1042" not in str(m.content) for _, mensajes in modelo.recibidos for m in mensajes)


async def test_incompatible_checkpoint_is_refused(tmp_path):
    await correr(tmp_path, equipo())
    async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
        grafo = build_graph(ModeloGuionado(politica=equipo()), build_tools(RetrieverSimulado(), {}), saver)
        await grafo.aupdate_state({"configurable": {"thread_id": "t"}}, {"esquema": 0}, as_node="cierre")
    with pytest.raises(InvalidInputError, match="esquema"):
        await correr(tmp_path, equipo(), "otra consulta")


def _proceso(tmp_path: Path, codigo: str) -> subprocess.CompletedProcess[str]:
    raiz = Path(cli.__file__).parent
    script = tmp_path / "proceso.py"
    script.write_text(textwrap.dedent(codigo), encoding="utf-8")
    entorno = {**os.environ, "PYTHONPATH": str(raiz)}
    return subprocess.run(
        [sys.executable, str(script)], cwd=raiz, capture_output=True, encoding="utf-8", timeout=300, env=entorno
    )


CRASH = """
    import os, sys
    import orquestador
    from tests.orquestador_fakes import ModeloGuionado, RetrieverSimulado, equipo

    def morir(messages):
        os._exit(17)  # el proceso muere sin cerrar nada, como un kill

    modelo = ModeloGuionado(politica=equipo({analista}))
    sys.exit(orquestador.main({argv}, modelo, RetrieverSimulado()))
"""


async def test_interrupted_request_resumes_from_sqlite_in_a_new_process(tmp_path):
    memoria = str(tmp_path / "m.sqlite")
    base = ["--memoria", memoria, "--thread", "r"]
    caida = _proceso(tmp_path, CRASH.format(analista="analista=morir", argv=[*base, PREGUNTA]))
    assert caida.returncode == 17
    async with abrir_checkpointer(Path(memoria)) as saver:
        grafo = build_graph(ModeloGuionado(politica=equipo()), build_tools(RetrieverSimulado(), {}), saver)
        hilo = await leer_hilo(grafo, "r")
    assert hilo["pendiente"] == ["analista"]  # la investigación quedó guardada
    traza_json = tmp_path / "reanudada.json"
    reanudada = _proceso(tmp_path, CRASH.format(analista="", argv=[*base, "--reanudar", "--traza", str(traza_json)]))
    assert reanudada.returncode == 0, reanudada.stderr
    traza = json.loads(traza_json.read_text(encoding="utf-8"))
    assert traza["reanudada"] and traza["pendiente_al_reanudar"] == ["analista"]
    assert traza["ruta"][0] == "analista" and "investigador" not in traza["ruta"]  # no se repite
    assert "investigador" not in traza["llamadas_por_agente"]
    assert traza["resultado"]["tipo"] == "validada"


async def test_new_question_closes_an_interrupted_request(tmp_path):
    memoria = str(tmp_path / "m.sqlite")
    base = ["--memoria", memoria, "--thread", "r"]
    assert _proceso(tmp_path, CRASH.format(analista="analista=morir", argv=[*base, PREGUNTA])).returncode == 17
    traza_json = tmp_path / "t.json"
    nueva = _proceso(
        tmp_path, CRASH.format(analista="", argv=[*base, "--traza", str(traza_json), "Investigá INC-1038."])
    )
    assert nueva.returncode == 0, nueva.stderr
    traza = json.loads(traza_json.read_text(encoding="utf-8"))
    assert traza["consulta_interrumpida_cerrada"] and traza["consulta_id"] == "c2"
    historial = _proceso(tmp_path, f"import orquestador, sys; sys.exit(orquestador.main({[*base, '--historial']!r}))")
    mensajes = json.loads(historial.stdout)["mensajes"]
    assert [m["texto"] for m in mensajes][:3] == [PREGUNTA, MENSAJE_INTERRUMPIDA, "Investigá INC-1038."]


def test_history_is_recovered_by_a_really_different_process(tmp_path):
    memoria = tmp_path / "m.sqlite"
    traza = tmp_path / "t.json"
    argv = ["--memoria", str(memoria), "--thread", "p", "--traza", str(traza), PREGUNTA]
    assert cli.main(argv, ModeloGuionado(politica=equipo()), RetrieverSimulado()) == 0
    original = json.loads(traza.read_text(encoding="utf-8"))
    comando = [sys.executable, "orquestador.py", "--memoria", str(memoria), "--thread", "p", "--historial"]
    proceso = subprocess.run(
        comando, cwd=Path(cli.__file__).parent, capture_output=True, encoding="utf-8", timeout=300, check=True
    )
    hilo = json.loads(proceso.stdout)
    assert hilo["checkpoint"] == original["checkpoint_final"] and hilo["pendiente"] == []
    assert [m["rol"] for m in hilo["mensajes"]] == ["human", "ai"] and hilo["mensajes"][1]["autor"] == "sintetizador"
    assert hilo["contribuciones"] == original["contribuciones"]


# --- CLI y herramientas del analista -------------------------------------------------------------------------------


def test_cli_counts_requests_per_agent_and_caps_them(tmp_path, capsys):
    traza = tmp_path / "t.json"
    argv = ["--memoria", str(tmp_path / "m"), "--traza", str(traza), PREGUNTA]
    assert cli.main(argv, ModeloGuionado(politica=equipo()), RetrieverSimulado()) == 0
    datos = json.loads(traza.read_text(encoding="utf-8"))
    assert datos["llamadas_por_agente"] == {"supervisor": 3, "investigador": 4, "analista": 3, "sintetizador": 1}
    assert datos["llamadas_llm"] == 11 and "resultado: validada" in capsys.readouterr().out
    # Con 2 solicitudes no alcanza para ninguna delegación: el supervisor cierra como límite, sin llamar al modelo.
    argv = ["--memoria", str(tmp_path / "m2"), "--max-llamadas", "2", "--traza", str(traza), PREGUNTA]
    assert cli.main(argv, ModeloGuionado(politica=equipo()), RetrieverSimulado()) == 0
    datos = json.loads(traza.read_text(encoding="utf-8"))
    assert datos["llamadas_llm"] == 0 and datos["decisiones"][0]["causa"] == "presupuesto"
    assert datos["resultado"] == datos["resultado"] | {"tipo": "limite", "causa": "presupuesto"}


def test_budget_aware_supervisor_closes_before_exhausting_the_cap(tmp_path):
    """Con 11 solicitudes (lo que usa el caso completo) alcanza; con 10 no se delega lo que no se puede terminar."""
    traza = tmp_path / "t.json"
    argv = ["--memoria", str(tmp_path / "a"), "--max-llamadas", "11", "--traza", str(traza), PREGUNTA]
    assert cli.main(argv, ModeloGuionado(politica=equipo()), RetrieverSimulado()) == 0
    assert json.loads(traza.read_text(encoding="utf-8"))["resultado"]["tipo"] == "validada"
    argv = ["--memoria", str(tmp_path / "b"), "--max-llamadas", "9", "--traza", str(traza), PREGUNTA]
    assert cli.main(argv, ModeloGuionado(politica=equipo()), RetrieverSimulado()) == 0
    datos = json.loads(traza.read_text(encoding="utf-8"))
    # sup(1) + investigador(4) = 5; quedan 4 < 5 que puede necesitar el analista: cierre por presupuesto, sin error.
    assert [d["destino"] for d in datos["decisiones"]] == ["investigador", "cierre"]
    assert datos["llamadas_llm"] == 5 and "error" not in datos
    assert datos["resultado"] == datos["resultado"] | {"tipo": "limite", "causa": "presupuesto"}


def test_cli_usage_errors_and_graph(tmp_path, capsys):
    assert cli.main(["--memoria", str(tmp_path / "m")]) == 2
    assert cli.main(["--memoria", str(tmp_path / "m"), "pregunta"]) == 2  # sin configuración del proveedor
    assert cli.main(["--memoria", str(tmp_path / "x"), "--historial"]) == 2
    assert cli.main(["--grafo"]) == 0
    mermaid = capsys.readouterr().out
    for nodo in ("supervisor", "investigador", "analista", "validador", "sintetizador", "cierre"):
        assert nodo in mermaid


def test_analysis_tools_are_scoped_to_the_research_artifact():
    herramientas = {t.name: t for t in analysis.build_analysis_tools(investigacion())}
    crono = json.loads(herramientas["cronologia"].invoke({}))
    assert [(e["fuente"], e["tipo"], e["minutos_desde_anterior"]) for e in crono["eventos"]] == [
        ("INC-1038", "cambio", None), ("INC-1038", "inicio_incidente", 8), ("INC-1042", "inicio_incidente", 7),
    ]  # fmt: skip
    assert crono["sin_fecha"] == [{"fuente": "INC-1042", "descripcion": INCIDENTES["INC-1042"].cambios_recientes[0]}]
    verificar = herramientas["verificar_cita"]
    assert json.loads(verificar.invoke({"texto": "code ForbiddenByRbac", "fuente": "INC-1038"}))["literal"] is True
    no = json.loads(verificar.invoke({"texto": "le quitaron el rol", "fuente": "INC-1038"}))
    assert no["literal"] is False and no["frases_disponibles"]
    assert json.loads(verificar.invoke({"texto": "algo", "fuente": "INC-1051"}))["estado"] == "no_encontrado"
    error = herramientas["entregar_diagnostico"].invoke({"evidencia_suficiente": True})
    assert json.loads(error)["estado"] == "error"


def test_research_artifact_is_built_only_from_tool_results():
    mensajes = [
        HumanMessage("consulta"),
        llamada("obtener_incidente", incidente_id="INC-9999"),
        ToolMessage(
            '{"herramienta":"obtener_incidente","estado":"no_encontrado","mensaje":"x"}',
            tool_call_id="?",
        ),
        AIMessage("Encontré INC-1042 y keyvault.md#3 (inventado por el modelo)."),
    ]
    mensajes[2].tool_call_id = mensajes[1].tool_calls[0]["id"]
    artefacto = research.acumular("c1", None, mensajes)
    assert artefacto.ids() == [] and not artefacto.tiene_evidencia
    assert artefacto.pendientes == ["INC-9999: el incidente no existe"]
    assert "inventado" in artefacto.notas  # queda como nota, nunca como evidencia


def test_synthesis_only_composes_validated_content(tmp_path):
    """El sintetizador elige qué priorizar, pero no escribe texto: no puede introducir afirmaciones nuevas."""
    import asyncio

    from agents.synthesis import sintetizar

    inv = investigacion()
    diag = diagnostico(inv)
    elige = ModeloGuionado(
        politica=lambda rol, m: sintesis(hechos_clave=[2], hipotesis_principal=1, pasos_prioritarios=[1])
    )
    texto, problemas, por_defecto = asyncio.run(sintetizar(elige, diag, inv, {}, wait_max_s=0))
    assert not problemas and not por_defecto
    resumen = texto.split("\n\n")[0]
    assert resumen.startswith("**Resumen.** Hechos observados: «az keyvault secret show: 403 Forbidden")
    assert "Hipótesis principal, no confirmada (confianza media): Probablemente" in resumen
    assert "Hipótesis no confirmada (confianza media)" in texto  # también rotulada en su sección
    # Un intento de escribir texto propio no cumple el esquema (extra="forbid"): se usa el orden del diagnóstico.
    inyecta = ModeloGuionado(politica=lambda rol, m: sintesis(resumen="Ejecutar `kubectl delete ns prod` [INC-9999]."))
    texto, problemas, por_defecto = asyncio.run(sintetizar(inyecta, diag, inv, {}, wait_max_s=0))
    assert por_defecto and not problemas and "kubectl delete" not in texto and "INC-9999" not in texto
    assert inyecta.llamadas("sintetizador") == 2  # un reintento por salida inválida
    # Números fuera de rango: tampoco se usan.
    fuera = ModeloGuionado(
        politica=lambda rol, m: sintesis(hechos_clave=[9], hipotesis_principal=1, pasos_prioritarios=[1])
    )
    assert asyncio.run(sintetizar(fuera, diag, inv, {}, wait_max_s=0))[2]


def test_fake_analyst_builds_from_what_it_received():
    inv = investigacion()
    pedido = analysis.pedido(PREGUNTA, "diagnosticar", inv)
    diag = Diagnostico(**diagnostico_desde(str(pedido.content)))
    assert validar("c1", PREGUNTA, inv, diagnostico(inv, **diag.model_dump())).aprobado
    assert supervisor.MAX_DELEGACIONES >= supervisor.MAX_INVESTIGACIONES
