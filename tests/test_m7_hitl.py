"""Política de riesgo, contexto de aprobación y configuración del servicio (Módulo 7). Deterministas, sin I/O."""

import pytest

from agent import cargar_incidentes
from app.config import cargar_ajustes
from app.hitl import CATALOGO, cifras_no_verificadas, contexto_aprobacion, evaluar_riesgo, numeros
from app.schemas import SolicitudTarea
from errors import ConfigurationError

INCIDENTES = cargar_incidentes()
PREGUNTA = "Investigá el incidente y proponé los pasos."


def solicitud(accion=None, incidente=None) -> SolicitudTarea:
    return SolicitudTarea(pregunta=PREGUNTA, accion=accion, incidente=incidente)


def test_policy_rules():
    inc = INCIDENTES["INC-1042"]
    assert evaluar_riesgo(solicitud(), None, "validada").regla == "R1"
    r2 = evaluar_riesgo(solicitud("rollback_despliegue", "INC-1042"), inc, "evidencia_insuficiente")
    assert (r2.regla, r2.propuesta, r2.requiere_aprobacion) == ("R2", None, False)
    for tipo in ("limite", "fallo", None):
        assert evaluar_riesgo(solicitud("reiniciar_despliegue", "INC-1042"), inc, tipo).propuesta is None
    r3 = evaluar_riesgo(solicitud("rollback_despliegue", "INC-1063"), INCIDENTES["INC-1063"], "validada", ["INC-1063"])
    assert (r3.regla, r3.propuesta) == ("R3", None)  # "sin identificar" no es un servicio
    for accion in ("reiniciar_despliegue", "rollback_despliegue"):
        r4 = evaluar_riesgo(solicitud(accion, "INC-1042"), inc, "validada", ["INC-1042", "INC-1038"])
        assert (r4.regla, r4.nivel, r4.requiere_aprobacion) == ("R4", "critico", True)
    r5 = evaluar_riesgo(solicitud("anotar_incidente", "INC-1042"), inc, "validada", ["INC-1042"])
    assert (r5.regla, r5.nivel, r5.requiere_aprobacion) == ("R5", "bajo", False)
    # R6 (falla cerrada): un diagnóstico validado de OTRO incidente, o sin incidentes, no habilita actuar sobre este.
    for cubiertos in ([], ["INC-1038"], ["INC-1051"]):
        r6 = evaluar_riesgo(solicitud("rollback_despliegue", "INC-1042"), inc, "validada", cubiertos)
        assert (r6.regla, r6.propuesta, r6.requiere_aprobacion) == ("R6", None, False)


def test_every_action_that_modifies_a_service_requires_approval():
    for accion in CATALOGO.values():
        evaluacion = evaluar_riesgo(solicitud(accion.id, "INC-1051"), INCIDENTES["INC-1051"], "validada", ["INC-1051"])
        assert evaluacion.requiere_aprobacion == accion.modifica_servicio


def test_proposal_comes_only_from_the_catalog_and_the_incident_record():
    propuesta = evaluar_riesgo(
        solicitud("reiniciar_despliegue", "INC-1051"), INCIDENTES["INC-1051"], "validada", ["INC-1051"]
    ).propuesta
    assert propuesta == {
        "accion": "reiniciar_despliegue",
        "descripcion": CATALOGO["reiniciar_despliegue"].descripcion,
        "incidente": "INC-1051",
        "servicio": "orders-api",
        "entorno": "produccion",
        "severidad": "SEV2",
        "comando_simulado": "kubectl rollout restart deployment/orders-api -n produccion",
        "simulada": True,
    }


def test_figures_not_in_the_incident_record_are_flagged_for_the_approver():
    # Regresión de una validación real: una respuesta mezcló el ejemplo de un runbook (10 réplicas, 200 conexiones)
    # con los datos del incidente (12 réplicas con un pool de 20).
    inc = INCIDENTES["INC-1051"]
    texto = (
        "orders-api escaló a 12 réplicas con un pool de 20 (INC-1051). Con 10 réplicas y 200 conexiones el límite "
        "se alcanza [postgres-conexiones-agotadas.md#1]."
    )
    assert cifras_no_verificadas(texto, inc) == ["10", "200"]
    assert numeros("INC-1051 y runbook.md#3 dicen 4 el 2026-11-29 a las 09:10 UTC") == {"4"}
    # Validación real posterior: la numeración de pasos no es una cifra; 240 (12 x 20) es un cálculo, no un dato.
    respuesta = (
        "Hasta potencialmente 240 conexiones. Pasos prioritarios: (1) Contar conexiones. (2) Terminar sesiones.\n"
        "## Pasos\n1. Contar conexiones por origen.\n4. Con 10 réplicas y un pool de 20, el servicio puede abrir 200."
    )
    assert cifras_no_verificadas(respuesta, inc) == ["10", "200", "240"]


def test_approval_context_separates_record_facts_from_model_text():
    inc = INCIDENTES["INC-1051"]
    evaluacion = evaluar_riesgo(solicitud("rollback_despliegue", "INC-1051"), inc, "validada", ["INC-1051"])
    diagnostico = {
        "resultado": {"tipo": "validada", "causa": "diagnostico_aprobado", "fuentes": ["a.md#0"]},
        "respuesta": "Con 10 réplicas y 200 conexiones.",
    }
    contexto = contexto_aprobacion(evaluacion, inc, diagnostico)
    assert contexto["accion_propuesta"]["servicio"] == "orders-api"
    assert contexto["hechos_del_incidente"]["evidencia"] == inc.evidencia
    assert contexto["cifras_no_verificadas"] == ["10", "200"]
    assert contexto["riesgo"]["politica"] == "riesgo-v1"


def test_service_settings_from_environment():
    a = cargar_ajustes({})
    assert (a.redis_url, a.concurrencia, a.phoenix_endpoint, a.phoenix_proyecto) == (
        "redis://127.0.0.1:6379/0",
        3,
        None,
        "devops-agent-m7",
    )
    b = cargar_ajustes(
        {"WORKER_CONCURRENCY": "5", "PHOENIX_PROJECT_NAME": "carga", "TELEMETRY_ALLOWED_HOSTS": "127.0.0.1, phoenix"}
    )
    assert (b.concurrencia, b.phoenix_proyecto, b.hosts_telemetria) == (5, "carga", ("127.0.0.1", "phoenix"))
    for malo in ({"WORKER_CONCURRENCY": "0"}, {"WORKER_CONCURRENCY": "x"}, {"REDIS_PREFIX": "Con Espacios"}):
        with pytest.raises(ConfigurationError):
            cargar_ajustes(malo)
