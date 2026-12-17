"""Trazas del Módulo 7 (prueba determinista previa a la inferencia real): jerarquía, correlación con el job,
aislamiento entre tareas concurrentes, conciliación de tokens sin doble conteo, errores visibles y endpoint local.

Spans reales de OpenTelemetry/OpenInference capturados en memoria (`InMemorySpanExporter`); modelo y Redis SIMULADOS.
La instrumentación de LangChain se instala solo durante este módulo y se retira al final.
"""

import asyncio
from collections import defaultdict

import pytest
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from app.observability import (
    RetrieverInstrumentado,
    costo_estimado,
    exigir_endpoint_permitido,
    version_prompts,
)
from app.schemas import DecisionRegistrada, Trabajo, ahora
from errors import ConfigurationError, LLMAuthenticationError
from tests.m7_fakes import PREGUNTA, TOKENS_ENTRADA, Entorno
from tests.orquestador_fakes import RetrieverSimulado, equipo


@pytest.fixture(scope="module")
def trazas():
    exportador = InMemorySpanExporter()
    proveedor = TracerProvider()
    proveedor.add_span_processor(SimpleSpanProcessor(exportador))
    instrumentador = LangChainInstrumentor()
    instrumentador.instrument(tracer_provider=proveedor, skip_dep_check=True)
    yield proveedor, exportador
    instrumentador.uninstrument()


def hex_traza(span: ReadableSpan) -> str:
    return format(span.context.trace_id, "032x")


def por_traza(spans) -> dict[str, list[ReadableSpan]]:
    agrupados: dict[str, list[ReadableSpan]] = defaultdict(list)
    for span in spans:
        agrupados[hex_traza(span)].append(span)
    return agrupados


def entorno_trazado(proveedor, **kwargs) -> Entorno:
    tracer = proveedor.get_tracer("pruebas")
    return Entorno(tracer=tracer, retriever=RetrieverInstrumentado(RetrieverSimulado(), tracer), **kwargs)


async def correr_hasta(entorno: Entorno, job_ids: list[str], estados: set[str]) -> list[Trabajo]:
    worker = entorno.worker()
    detener = asyncio.Event()
    tarea = asyncio.create_task(worker.correr(detener))
    for _ in range(400):
        actuales = [await entorno.almacen.obtener(j) for j in job_ids]
        if all(t.estado in estados for t in actuales):
            break
        await asyncio.sleep(0.05)
    detener.set()
    await tarea
    return actuales


async def test_concurrent_jobs_produce_isolated_hierarchical_traces(trazas):
    proveedor, exportador = trazas
    exportador.clear()
    entorno = entorno_trazado(proveedor, demora_s=0.02, concurrencia=3)
    creados = [await entorno.crear(f"{PREGUNTA} (caso {i})") for i in range(2)]
    creados.append(await entorno.crear(accion="rollback_despliegue", incidente="INC-1042"))
    ids = [c.job_id for c in creados]
    actuales = await correr_hasta(entorno, ids, {"DONE", "WAITING_APPROVAL"})
    assert [t.estado for t in actuales] == ["DONE", "DONE", "WAITING_APPROVAL"]
    segmentos = [t.metricas.segmentos[0] for t in actuales]
    assert max(s.inicio for s in segmentos) < min(s.fin for s in segmentos)  # las tres corrieron a la vez

    grupos = por_traza(exportador.get_finished_spans())
    assert len(grupos) == 3
    for trabajo, segmento in zip(actuales, segmentos, strict=True):
        spans = grupos[segmento.trace_id]  # la traza del job es la que guardó el worker
        raices = [s for s in spans if s.parent is None]
        assert [r.name for r in raices] == ["tarea.ejecucion"]
        raiz = raices[0]
        assert raiz.attributes["tarea.job_id"] == trabajo.job_id
        assert raiz.attributes["session.id"] == trabajo.job_id
        assert raiz.attributes["openinference.span.kind"] == "AGENT"
        assert raiz.attributes["llm.prompt_template.version"] == version_prompts()
        assert not any(k.startswith("llm.token_count") for k in raiz.attributes)  # sin doble conteo
        sesiones = {s.attributes.get("session.id") for s in spans if s.attributes.get("session.id")}
        assert sesiones == {trabajo.job_id}  # ningún span de otro job
        ids_validos = {s.context.span_id for s in spans}
        assert all(s.parent is None or s.parent.span_id in ids_validos for s in spans)  # árbol completo
        llm = [s for s in spans if s.attributes.get("openinference.span.kind") == "LLM"]
        assert len(llm) == segmento.llamadas_llm > 0
        assert sum(s.attributes.get("llm.token_count.prompt", 0) for s in llm) == segmento.tokens_entrada
        assert segmento.tokens_entrada == TOKENS_ENTRADA * segmento.llamadas_llm
        nombres = {s.name for s in spans}
        assert {"orquestador", "supervisor", "investigador", "analista", "validador"} <= nombres
        por_id = {s.context.span_id: s for s in spans}
        recuperaciones = [s for s in spans if s.attributes.get("openinference.span.kind") == "RETRIEVER"]
        assert recuperaciones and all(por_id[s.parent.span_id].name == "buscar_runbooks" for s in recuperaciones)
        assert raiz.attributes["tarea.llamadas_llm"] == segmento.llamadas_llm

    exportador.clear()
    pausado = actuales[2]
    registrada = DecisionRegistrada(aprobado=True, operador="oncall-1", decidido_en=ahora())
    await entorno.almacen.transicionar(
        pausado.job_id,
        {"WAITING_APPROVAL"},
        lambda t: t.con_estado("PENDING").model_copy(update={"decision": registrada}),
        encolar=True,
    )
    (final,) = await correr_hasta(entorno, [pausado.job_id], {"DONE"})
    reanudacion = final.metricas.segmentos[1]
    (spans,) = por_traza(exportador.get_finished_spans()).values()
    raiz = next(s for s in spans if s.parent is None)
    assert raiz.name == "tarea.reanudacion" and raiz.attributes["session.id"] == pausado.job_id
    assert hex_traza(raiz) == reanudacion.trace_id != segmentos[2].trace_id  # la espera humana no entra en la traza
    assert not [s for s in spans if s.attributes.get("openinference.span.kind") == "LLM"]


async def test_failed_job_marks_its_trace_as_error(trazas):
    proveedor, exportador = trazas
    exportador.clear()
    entorno = entorno_trazado(proveedor, politica=equipo(supervisor=lambda m: LLMAuthenticationError("no")))
    creado = await entorno.crear()
    fallido = await entorno.procesar_siguiente(entorno.worker())
    assert fallido is not None and fallido.estado == "FAILED"
    spans = por_traza(exportador.get_finished_spans())[fallido.metricas.segmentos[0].trace_id]
    raiz = next(s for s in spans if s.parent is None)
    assert raiz.status.status_code == StatusCode.ERROR and raiz.attributes["tarea.job_id"] == creado.job_id
    assert any(e.name == "exception" for e in raiz.events)
    assert any(
        s.attributes.get("openinference.span.kind") == "LLM" and s.status.status_code == StatusCode.ERROR for s in spans
    )


def test_telemetry_endpoint_must_be_local():
    permitidos = ("127.0.0.1", "localhost", "::1", "phoenix")
    for bueno in ("http://127.0.0.1:6006/v1/traces", "http://phoenix:6006/v1/traces", "http://[::1]:6006/v1/traces"):
        exigir_endpoint_permitido(bueno, permitidos)
    for malo in ("https://app.phoenix.arize.com/v1/traces", "http://10.0.0.5:6006/v1/traces", "http://phoenix.evil"):
        with pytest.raises(ConfigurationError):
            exigir_endpoint_permitido(malo, permitidos)


def test_cost_estimate_uses_list_prices_and_unknown_models_have_none():
    assert costo_estimado("claude-haiku-4-5", 1_000_000, 100_000) == pytest.approx(1.5)
    assert costo_estimado("modelo-desconocido", 10, 10) is None
