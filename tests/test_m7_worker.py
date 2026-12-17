"""Worker y grafo de la tarea (Módulo 7): ciclo de vida, aprobación humana, errores y recuperación.

Grafo del Módulo 6, herramientas y validación reales; modelo, Redis y checkpointer SIMULADOS (`tests/m7_fakes.py`).
"""

import asyncio
import json

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from app.graph import AccionNoAutorizada
from app.schemas import DecisionRegistrada, ErrorSeguro, Trabajo, ahora
from app.store import TransicionInvalida
from errors import LLMAuthenticationError
from tests.m7_fakes import PREGUNTA, SECRETO, TOKENS_ENTRADA, TOKENS_SALIDA, Entorno
from tests.orquestador_fakes import decision, equipo


async def decidir(entorno: Entorno, job_id: str, aprobado: bool, operador: str = "oncall-1") -> Trabajo:
    """Lo mismo que hace POST /approve: WAITING_APPROVAL -> PENDING con la decisión, y encola la reanudación."""
    registrada = DecisionRegistrada(aprobado=aprobado, operador=operador, decidido_en=ahora())
    return await entorno.almacen.transicionar(
        job_id,
        {"WAITING_APPROVAL"},
        lambda t: t.con_estado("PENDING").model_copy(update={"decision": registrada}),
        encolar=True,
    )


def estados(trabajo: Trabajo) -> list[str]:
    return [t.estado for t in trabajo.transiciones]


async def test_read_only_task_completes_without_approval_and_reports_metrics():
    entorno = Entorno()
    creado = await entorno.crear()
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.job_id == creado.job_id
    assert final.estado == "DONE" and estados(final) == ["PENDING", "RUNNING", "DONE"]
    assert final.resultado["diagnostico"]["tipo"] == "validada"
    assert final.resultado["accion"]["estado"] == "no_solicitada"
    assert final.resultado["riesgo"]["regla"] == "R1" and final.aprobacion is None
    fuentes = final.resultado["diagnostico"]["fuentes"]
    assert fuentes and all(f in final.resultado["respuesta"] for f in fuentes)
    m = final.metricas
    assert len(m.segmentos) == 1 and m.segmentos[0].fase == "ejecucion" and m.segmentos[0].worker == "w1"
    assert m.llamadas_llm > 0 and m.tokens_entrada == TOKENS_ENTRADA * m.llamadas_llm
    assert m.tokens_salida == TOKENS_SALIDA * m.llamadas_llm
    assert m.costo_estimado_usd == pytest.approx((m.tokens_entrada * 1 + m.tokens_salida * 5) / 1e6)
    assert m.espera_en_cola_ms is not None and m.ejecucion_ms is not None and m.total_ms is not None
    assert m.espera_aprobacion_ms is None
    assert await entorno.redis.llen(entorno.almacen.procesando("w1")) == 0
    assert await entorno.redis.llen(entorno.ejecutor.bitacora) == 0


async def test_low_risk_action_runs_without_approval():
    entorno = Entorno()
    await entorno.crear(accion="anotar_incidente", incidente="INC-1042")
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.estado == "DONE" and "WAITING_APPROVAL" not in estados(final)
    assert final.resultado["riesgo"]["regla"] == "R5" and final.resultado["accion"]["estado"] == "ejecutada"
    efecto = await entorno.ejecutor.efecto(final.job_id)
    assert efecto is not None and efecto["accion"] == "anotar_incidente" and efecto["aprobado_por"] is None


async def test_critical_action_pauses_before_any_effect_and_frees_the_worker():
    entorno = Entorno()
    creado = await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    worker = entorno.worker()
    pausado = await entorno.procesar_siguiente(worker)
    assert pausado is not None and pausado.estado == "WAITING_APPROVAL" and pausado.worker is None
    contexto = pausado.aprobacion
    assert contexto["accion_propuesta"]["servicio"] == "checkout-api"
    comando = contexto["accion_propuesta"]["comando_simulado"]
    assert comando == "kubectl rollout undo deployment/checkout-api -n produccion"
    assert contexto["riesgo"]["nivel"] == "critico" and contexto["riesgo"]["regla"] == "R4"
    assert contexto["diagnostico"]["tipo"] == "validada"
    assert contexto["hechos_del_incidente"]["id"] == "INC-1042"
    assert await entorno.ejecutor.efecto(creado.job_id) is None  # ningún efecto antes de aprobar
    assert await entorno.redis.llen(entorno.almacen.procesando(worker.id)) == 0  # el worker quedó libre
    grafo = entorno.grafo()
    estado = await grafo.aget_state({"configurable": {"thread_id": creado.job_id}})
    assert estado.next == ("aprobacion",) and estado.interrupts


async def test_approval_resumes_the_same_thread_and_executes_the_action_once():
    entorno = Entorno()
    creado = await entorno.crear(accion="reiniciar_despliegue", incidente="INC-1042")
    await entorno.procesar_siguiente(entorno.worker("w1"))
    llamadas_antes = (await entorno.almacen.obtener(creado.job_id)).metricas.llamadas_llm
    await decidir(entorno, creado.job_id, aprobado=True)
    final = await entorno.procesar_siguiente(entorno.worker("w2"))  # otro worker: la identidad es el job_id
    assert final is not None and final.estado == "DONE"
    assert estados(final) == ["PENDING", "RUNNING", "WAITING_APPROVAL", "PENDING", "RUNNING", "DONE"]
    assert final.resultado["accion"]["estado"] == "ejecutada"
    assert final.resultado["accion"]["efecto"]["aprobado_por"] == "oncall-1"
    assert [s.fase for s in final.metricas.segmentos] == ["ejecucion", "reanudacion"]
    assert final.metricas.segmentos[1].llamadas_llm == 0  # reanudar no repite el diagnóstico
    assert final.metricas.llamadas_llm == llamadas_antes
    assert final.metricas.espera_aprobacion_ms is not None and final.metricas.espera_reanudacion_ms is not None
    assert await entorno.redis.llen(entorno.ejecutor.bitacora) == 1


async def test_rejection_ends_rejected_without_effects():
    entorno = Entorno()
    creado = await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    await entorno.procesar_siguiente(entorno.worker())
    await decidir(entorno, creado.job_id, aprobado=False, operador="sre-lead")
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.estado == "REJECTED"
    assert final.resultado["accion"] == {"estado": "rechazada", "motivo": "rechazada por sre-lead", "efecto": None}
    assert await entorno.ejecutor.efecto(creado.job_id) is None
    assert await entorno.redis.llen(entorno.ejecutor.bitacora) == 0


async def test_critical_action_is_not_proposed_without_a_validated_diagnosis():
    def supervisor_cierra(messages):
        return decision("cierre", "no investigo")

    entorno = Entorno(politica=equipo(supervisor=supervisor_cierra))
    await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.estado == "DONE"
    assert final.resultado["diagnostico"]["tipo"] == "evidencia_insuficiente"
    assert final.resultado["riesgo"]["regla"] == "R2" and final.resultado["accion"]["estado"] == "no_propuesta"
    assert await entorno.redis.llen(entorno.ejecutor.bitacora) == 0


async def test_provider_error_is_persisted_as_failed_with_a_safe_message_and_the_worker_continues():
    def falla(messages):
        return LLMAuthenticationError(f"clave inválida {SECRETO}")

    entorno = Entorno(politica=equipo(supervisor=falla))
    malo = await entorno.crear()
    worker = entorno.worker()
    fallido = await entorno.procesar_siguiente(worker)
    assert fallido is not None and fallido.job_id == malo.job_id and fallido.estado == "FAILED"
    assert fallido.error is not None and fallido.error.tipo == "LLMAuthenticationError"
    assert SECRETO not in fallido.model_dump_json()
    assert fallido.metricas.segmentos[0].errores_llm >= 1
    entorno.politica = equipo()  # el mismo worker sigue con la próxima tarea
    bueno = await entorno.crear()
    final = await entorno.procesar_siguiente(worker)
    assert final is not None and final.job_id == bueno.job_id and final.estado == "DONE"


async def test_unexpected_exception_is_failed_without_leaking_its_text():
    def explota(messages):
        return RuntimeError(f"detalle interno con {SECRETO}")

    entorno = Entorno(politica=equipo(supervisor=explota))
    await entorno.crear()
    fallido = await entorno.procesar_siguiente(entorno.worker())
    assert fallido is not None and fallido.estado == "FAILED"
    assert fallido.error == ErrorSeguro(tipo="RuntimeError", mensaje="Error interno del worker.")
    assert "detalle interno" not in fallido.model_dump_json()


async def test_llm_budget_is_a_bounded_domain_closure_not_a_failure():
    entorno = Entorno(max_llamadas_llm=1)
    await entorno.crear()
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.estado == "DONE"
    assert final.resultado["diagnostico"]["tipo"] == "limite"
    assert final.resultado["diagnostico"]["causa"] == "presupuesto"


async def test_duplicate_or_stale_messages_are_ignored():
    entorno = Entorno()
    creado = await entorno.crear()
    worker = entorno.worker()
    await entorno.procesar_siguiente(worker)
    duplicado = json.dumps({"job_id": creado.job_id})
    assert await worker.procesar(duplicado) is None
    assert (await entorno.almacen.obtener(creado.job_id)).estado == "DONE"
    assert await worker.procesar(json.dumps({"job_id": "f" * 32})) is None


async def test_resume_without_a_pending_interrupt_fails_explicitly():
    entorno = Entorno()
    creado = await entorno.crear()
    await entorno.procesar_siguiente(entorno.worker())  # terminó DONE: no hay aprobación pendiente
    registrada = DecisionRegistrada(aprobado=True, operador="x", decidido_en=ahora())
    await entorno.redis.set(
        entorno.almacen.clave(creado.job_id),
        (await entorno.almacen.obtener(creado.job_id))
        .model_copy(update={"estado": "PENDING", "decision": registrada})
        .model_dump_json(),
    )
    await entorno.redis.lpush(entorno.almacen.cola, json.dumps({"job_id": creado.job_id}))
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.estado == "FAILED" and final.error.tipo == "CheckpointSinAprobacion"


async def test_invalid_resume_value_never_executes_the_action():
    entorno = Entorno()
    creado = await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    await entorno.procesar_siguiente(entorno.worker())
    grafo = entorno.grafo()
    config = {"configurable": {"thread_id": creado.job_id}}
    for invalido in ({"aprobado": "true", "operador": "x", "decidido_en": ahora()}, "sí", {"aprobado": True}):
        with pytest.raises(ValidationError):
            await grafo.ainvoke(Command(resume=invalido), config)
        assert await entorno.ejecutor.efecto(creado.job_id) is None
    assert (await grafo.aget_state(config)).next == ("aprobacion",)  # sigue esperando una decisión válida


async def test_critical_action_cannot_run_without_approval_even_if_routed_there():
    entorno = Entorno()
    creado = await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    await entorno.procesar_siguiente(entorno.worker())
    grafo = entorno.grafo()
    config = {"configurable": {"thread_id": creado.job_id}}
    with pytest.raises(AccionNoAutorizada, match="aprobación válida"):  # un error de ruteo no basta para ejecutar
        await grafo.ainvoke(Command(goto="ejecutar_accion"), config)
    assert await entorno.ejecutor.efecto(creado.job_id) is None


async def test_concurrent_jobs_overlap_and_stay_isolated():
    entorno = Entorno(demora_s=0.02, concurrencia=3)
    creados = [await entorno.crear(f"{PREGUNTA} (caso {i})") for i in range(3)]
    worker = entorno.worker()
    detener = asyncio.Event()
    corriendo = asyncio.create_task(worker.correr(detener))
    for _ in range(400):
        actuales = [await entorno.almacen.obtener(c.job_id) for c in creados]
        if all(t.estado == "DONE" for t in actuales):
            break
        await asyncio.sleep(0.05)
    detener.set()
    await corriendo
    assert [t.estado for t in actuales] == ["DONE"] * 3
    assert [t.solicitud.pregunta for t in actuales] == [c.solicitud.pregunta for c in creados]
    segmentos = sorted((t.metricas.segmentos[0].inicio, t.metricas.segmentos[0].fin) for t in actuales)
    assert segmentos[1][0] < segmentos[0][1] and segmentos[2][0] < segmentos[0][1]  # se solaparon
    assert not await entorno.redis.exists(entorno.almacen.latido(worker.id))  # se retiró al detenerse


async def test_stopping_the_worker_mid_task_leaves_it_failed_not_running():
    entorno = Entorno(demora_s=0.2)
    creado = await entorno.crear()
    worker = entorno.worker()
    detener = asyncio.Event()
    corriendo = asyncio.create_task(worker.correr(detener))
    for _ in range(100):
        if (await entorno.almacen.obtener(creado.job_id)).estado == "RUNNING":
            break
        await asyncio.sleep(0.02)
    detener.set()
    await corriendo
    final = await entorno.almacen.obtener(creado.job_id)
    assert final.estado == "FAILED" and final.error.tipo == "Cancelada"
    assert await entorno.redis.llen(entorno.almacen.procesando(worker.id)) == 0


async def test_recovery_fails_orphaned_running_jobs_and_requeues_untouched_ones():
    entorno = Entorno()
    corriendo = await entorno.crear("tarea que estaba corriendo")
    tomada = await entorno.crear("tarea tomada pero no empezada")
    muerto = "worker-muerto"
    for _ in range(2):
        await entorno.almacen.tomar(muerto, espera_s=1)
    await entorno.almacen.transicionar(corriendo.job_id, {"PENDING"}, lambda t: t.con_estado("RUNNING"))
    recuperacion = await entorno.almacen.recuperar_huerfanos("w-nuevo")
    assert recuperacion.fallidas == [corriendo.job_id] and recuperacion.reencoladas == [tomada.job_id]
    fallida = await entorno.almacen.obtener(corriendo.job_id)
    assert fallida.estado == "FAILED" and fallida.error.tipo == "WorkerInterrumpido"
    assert await entorno.redis.llen(entorno.almacen.procesando(muerto)) == 0
    final = await entorno.procesar_siguiente(entorno.worker("w-nuevo"))
    assert final is not None and final.job_id == tomada.job_id and final.estado == "DONE"


async def test_live_workers_are_not_recovered():
    entorno = Entorno()
    creado = await entorno.crear()
    vivo = "worker-vivo"
    await entorno.almacen.latir(vivo, 30)
    await entorno.almacen.tomar(vivo, espera_s=1)
    await entorno.almacen.transicionar(creado.job_id, {"PENDING"}, lambda t: t.con_estado("RUNNING"))
    recuperacion = await entorno.almacen.recuperar_huerfanos("otro")
    assert recuperacion.fallidas == [] and (await entorno.almacen.obtener(creado.job_id)).estado == "RUNNING"


async def test_concurrent_decisions_apply_exactly_once():
    entorno = Entorno()
    creado = await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    await entorno.procesar_siguiente(entorno.worker())
    resultados = await asyncio.gather(
        decidir(entorno, creado.job_id, aprobado=True, operador="a"),
        decidir(entorno, creado.job_id, aprobado=False, operador="b"),
        return_exceptions=True,
    )
    ganadores = [r for r in resultados if isinstance(r, Trabajo)]
    assert len(ganadores) == 1 and sum(isinstance(r, TransicionInvalida) for r in resultados) == 1
    assert await entorno.redis.llen(entorno.almacen.cola) == 1  # una sola reanudación encolada
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.decision.operador == ganadores[0].decision.operador


async def test_repeated_action_execution_is_idempotent():
    entorno = Entorno()
    propuesta = {"accion": "reiniciar_despliegue", "servicio": "checkout-api", "comando_simulado": "x"}
    registros = await asyncio.gather(*(entorno.ejecutor.ejecutar("a" * 32, propuesta, None) for _ in range(5)))
    assert sum(not r["repetido"] for r in registros) == 1
    assert await entorno.redis.llen(entorno.ejecutor.bitacora) == 1
