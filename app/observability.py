"""Trazas del Módulo 7 hacia Arize Phoenix LOCAL (OpenTelemetry + OpenInference).

Fuentes de spans (una traza por segmento de ejecución de una tarea):

1. Un span raíz manual por segmento (`tarea.ejecucion` o `tarea.reanudacion`, tipo AGENT) con el `job_id` como
   `session.id`, la versión de los prompts y, al terminar, el estado, las llamadas y los tokens contados por el worker
   en atributos propios (`tarea.*`). No usa los atributos `llm.token_count.*`: Phoenix suma esos atributos para
   tokens y costo, y repetirlos en la raíz los contaría dos veces.
2. `openinference-instrumentation-langchain`: el grafo de LangGraph, sus nodos, los subgrafos de los especialistas,
   cada llamada al LLM (con modelo, proveedor y tokens) y cada herramienta. Es la ÚNICA fuente de spans LLM: no se
   instrumenta además el SDK de Anthropic (contaría los tokens dos veces).
3. Spans manuales de la búsqueda en ChromaDB (RETRIEVER, con los documentos y su similitud) y del embedding local
   (EMBEDDING), por composición: el `Retriever` del Módulo 3 se envuelve, no se modifica.

Aislamiento entre tareas concurrentes: la raíz se abre con `start_as_current_span` y los atributos de sesión con
`using_attributes`, ambos en variables de contexto, que cada tarea de asyncio copia al crearse. El instrumentador de
LangChain no fija el contexto actual de OpenTelemetry, así que los spans manuales buscan su padre con
`get_current_span()` del instrumentador (el span de la herramienta que los llama).

Seguridad: el endpoint debe ser un host permitido (local por defecto) y no se envía nada a servicios externos.
"""

import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

from langchain_core.embeddings import Embeddings
from openinference.instrumentation import using_attributes
from openinference.instrumentation.langchain import LangChainInstrumentor, get_current_span
from openinference.semconv.trace import (
    DocumentAttributes,
    EmbeddingAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from agents.runtime import huella_del_codigo
from errors import ConfigurationError
from rag.chain import FragmentRetriever
from rag.store import Fragmento

SERVICIO = "devops-agent-worker"
KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND

# USD por millón de tokens (entrada, salida), precios públicos de lista. Es una ESTIMACIÓN del worker; Phoenix calcula
# su propio costo con su tabla de precios a partir de los spans LLM.
PRECIOS_USD_POR_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-opus-4-5": (5.0, 25.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.5, 10.0),
}


def costo_estimado(modelo: str, tokens_entrada: int, tokens_salida: int) -> float | None:
    precios = PRECIOS_USD_POR_MTOK.get(modelo)
    if precios is None:
        return None
    return round((tokens_entrada * precios[0] + tokens_salida * precios[1]) / 1_000_000, 6)


def version_prompts() -> str:
    """Identidad reproducible de los prompts: la huella del código del orquestador (prompts, grafo y agentes)."""
    return f"orquestador-{huella_del_codigo()}"


def exigir_endpoint_permitido(endpoint: str, permitidos: Sequence[str]) -> None:
    host = urlparse(endpoint).hostname
    if host not in set(permitidos):
        raise ConfigurationError(
            f"El endpoint de trazas debe apuntar a un Phoenix local ({', '.join(permitidos)}); recibido host {host!r}"
        )


_instrumentado = False


def instrumentar(proveedor: TracerProvider) -> None:
    """Instala la instrumentación de LangChain una sola vez por proceso."""
    global _instrumentado
    if not _instrumentado:
        LangChainInstrumentor().instrument(tracer_provider=proveedor, skip_dep_check=True)
        _instrumentado = True


def configurar_phoenix(endpoint: str, proyecto: str, permitidos: Sequence[str]) -> TracerProvider:
    """Proveedor de trazas hacia Phoenix local (OTLP HTTP, procesador por lotes) con la instrumentación instalada."""
    from phoenix.otel import register  # solo el worker con trazas lo importa

    exigir_endpoint_permitido(endpoint, permitidos)
    proveedor = register(
        project_name=proyecto,
        endpoint=endpoint,
        protocol="http/protobuf",
        batch=True,
        auto_instrument=False,
        set_global_tracer_provider=False,
        verbose=False,
    )
    instrumentar(proveedor)
    return proveedor


def tracer_de(proveedor: TracerProvider | None) -> Tracer:
    return proveedor.get_tracer(SERVICIO) if proveedor is not None else trace.NoOpTracer()


def id_de_traza(span: Span) -> str | None:
    contexto = span.get_span_context()
    return format(contexto.trace_id, "032x") if contexto.is_valid else None


@contextmanager
def span_de_tarea(tracer: Tracer, job_id: str, fase: str, pregunta: str, metadatos: dict[str, Any]) -> Iterator[Span]:
    """Raíz de un segmento de ejecución. Todos los spans de LangChain dentro heredan la sesión y los metadatos."""
    version = version_prompts()
    metadatos = {"job_id": job_id, "fase": fase, "prompt_version": version, **metadatos}
    atributos = {
        KIND: OpenInferenceSpanKindValues.AGENT.value,
        SpanAttributes.SESSION_ID: job_id,
        SpanAttributes.INPUT_VALUE: pregunta,
        SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION: version,
        "tarea.job_id": job_id,
        "tarea.fase": fase,
    }
    with (
        using_attributes(
            session_id=job_id, metadata=metadatos, tags=["devops-agent", fase], prompt_template_version=version
        ),
        tracer.start_as_current_span(f"tarea.{fase}", attributes=atributos, record_exception=False) as span,
    ):
        yield span


def cerrar_span_de_tarea(span: Span, atributos: dict[str, Any], salida: str, error: BaseException | None) -> None:
    span.set_attributes({k: v for k, v in atributos.items() if v is not None})
    if salida:
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, salida)
    if error is not None:
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, type(error).__name__))
    else:
        span.set_status(Status(StatusCode.OK))


# --- Búsqueda y embeddings (composición sobre el Módulo 3) --------------------------------------------------------


def _contexto_padre() -> Any:
    padre = get_current_span()
    return trace.set_span_in_context(padre) if padre is not None else None


def _marcar_error(span: Span, exc: BaseException) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))


class EmbeddingsInstrumentados(Embeddings):
    """Delegan en los embeddings reales y registran un span EMBEDDING por consulta."""

    def __init__(self, base: Embeddings, tracer: Tracer) -> None:
        self.base = base
        self.tracer = tracer

    @property
    def model_name(self) -> str:  # lo usa el Retriever para comprobar la compatibilidad del índice
        return str(getattr(self.base, "model_name", type(self.base).__name__))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(text)

    async def aembed_query(self, text: str) -> list[float]:
        atributos = {
            KIND: OpenInferenceSpanKindValues.EMBEDDING.value,
            SpanAttributes.EMBEDDING_MODEL_NAME: self.model_name,
            f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0.{EmbeddingAttributes.EMBEDDING_TEXT}": text,
        }
        with self.tracer.start_as_current_span("embedding.local", attributes=atributos) as span:
            try:
                return await self.base.aembed_query(text)
            except BaseException as exc:
                _marcar_error(span, exc)
                raise


class RetrieverInstrumentado:
    """Cumple `FragmentRetriever` y registra un span RETRIEVER hijo de la herramienta que lo llama."""

    def __init__(self, base: FragmentRetriever, tracer: Tracer) -> None:
        self.base = base
        self.tracer = tracer

    async def aretrieve(self, pregunta: str) -> list[Fragmento]:
        atributos: dict[str, Any] = {
            KIND: OpenInferenceSpanKindValues.RETRIEVER.value,
            SpanAttributes.INPUT_VALUE: pregunta,
            "db.system": "chromadb",
        }
        with self.tracer.start_as_current_span(
            "chroma.retrieve", context=_contexto_padre(), attributes=atributos
        ) as span:
            try:
                fragmentos = await self.base.aretrieve(pregunta)
            except BaseException as exc:
                _marcar_error(span, exc)
                raise
            for i, f in enumerate(fragmentos):
                base = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}."
                span.set_attribute(base + DocumentAttributes.DOCUMENT_ID, f.id)
                span.set_attribute(base + DocumentAttributes.DOCUMENT_CONTENT, f.texto)
                if f.similitud is not None:
                    span.set_attribute(base + DocumentAttributes.DOCUMENT_SCORE, f.similitud)
            span.set_attribute("retrieval.n_documents", len(fragmentos))
            return fragmentos


def huella_corta(texto: str) -> str:
    return hashlib.sha256(texto.encode()).hexdigest()[:12]
