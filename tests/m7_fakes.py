"""Dobles de prueba del Módulo 7. SIMULADOS: sin proveedor, sin claves y sin servidor Redis.

Redis es `fakeredis` (mismo protocolo de comandos: transacciones `WATCH`/`MULTI`, `BLMOVE`, `SCAN`); los checkpoints
de LangGraph usan `InMemorySaver` (el checkpointer de Redis real se verifica aparte, con un servidor). El equipo de
agentes es el `ModeloGuionado` de los tests del Módulo 6, con una demora opcional (para observar concurrencia) y un
uso de tokens fijo por respuesta (para conciliar los tokens de la telemetría con los del worker).
"""

import asyncio
from typing import Any

from fakeredis import FakeAsyncRedis
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry import trace
from opentelemetry.trace import Tracer

from agent import build_tools, cargar_incidentes
from app.graph import build_task_graph
from app.hitl import EjecutorRedis
from app.schemas import SolicitudTarea, Trabajo
from app.store import Almacen
from app.worker import Componentes, Worker
from tests.orquestador_fakes import ModeloGuionado, RetrieverSimulado, equipo

PREGUNTA = "Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos a seguir, con referencias."
# Clave FALSA con el formato real; armada por partes para que el control de entregas no la confunda con una clave.
SECRETO = "sk-" + "ant-api03-SECRETODEPRUEBA0123456789abcdef"
TOKENS_ENTRADA, TOKENS_SALIDA = 100, 20  # por respuesta del modelo simulado


class ModeloConUso(ModeloGuionado):
    """El modelo guionado del Módulo 6, con `usage_metadata` y una demora asíncrona opcional."""

    demora_s: float = 0.0

    async def _agenerate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        if self.demora_s:
            await asyncio.sleep(self.demora_s)
        resultado = await super()._agenerate(messages, *args, **kwargs)
        mensaje = resultado.generations[0].message.model_copy(
            update={
                "usage_metadata": {
                    "input_tokens": TOKENS_ENTRADA,
                    "output_tokens": TOKENS_SALIDA,
                    "total_tokens": TOKENS_ENTRADA + TOKENS_SALIDA,
                }
            }
        )
        return ChatResult(generations=[ChatGeneration(message=mensaje)])


class Entorno:
    """Redis simulado, checkpointer en memoria y fábrica de workers que comparten ambos."""

    def __init__(
        self,
        *,
        politica: Any = None,
        demora_s: float = 0.0,
        max_llamadas_llm: int = 24,
        concurrencia: int = 3,
        tracer: Tracer | None = None,
        retriever: Any = None,
        modelo: Any = None,
    ) -> None:
        self.redis = FakeAsyncRedis()
        self.almacen = Almacen(self.redis, "prueba")
        self.ejecutor = EjecutorRedis(self.redis, "prueba")
        self.checkpointer = InMemorySaver()
        self.politica = politica or equipo()
        self.demora_s = demora_s
        self.max_llamadas_llm = max_llamadas_llm
        self.concurrencia = concurrencia
        self.tracer = tracer or trace.NoOpTracer()
        self.retriever = retriever or RetrieverSimulado()
        self.modelo = modelo
        self.incidentes = cargar_incidentes()

    def fabrica_modelo(self) -> tuple[Any, str | None, str]:
        modelo = self.modelo or ModeloConUso(politica=self.politica, demora_s=self.demora_s)
        return modelo, SECRETO, "claude-haiku-4-5"

    def worker(self, worker_id: str = "w1") -> Worker:
        componentes = Componentes(
            almacen=self.almacen,
            checkpointer=self.checkpointer,
            tools=build_tools(self.retriever, self.incidentes),
            incidentes=dict(self.incidentes),
            ejecutor=self.ejecutor,
            fabrica_modelo=self.fabrica_modelo,
            tracer=self.tracer,
            max_llamadas_llm=self.max_llamadas_llm,
            concurrencia=self.concurrencia,
            latido_s=0.05,
            vida_latido_s=2,
        )
        return Worker(componentes, worker_id)

    def grafo(self) -> Any:
        """El grafo de la tarea sobre el mismo checkpointer (para inspeccionar o forzar estados)."""
        return build_task_graph(
            ModeloConUso(politica=self.politica),
            build_tools(self.retriever, self.incidentes),
            self.incidentes,
            self.ejecutor,
            self.checkpointer,
        )

    async def crear(self, pregunta: str = PREGUNTA, **campos: Any) -> Trabajo:
        return await self.almacen.crear(SolicitudTarea(pregunta=pregunta, **campos))

    async def procesar_siguiente(self, worker: Worker) -> Trabajo | None:
        mensaje = await self.almacen.tomar(worker.id, espera_s=1)
        assert mensaje is not None, "la cola estaba vacía"
        return await worker.procesar(mensaje)
