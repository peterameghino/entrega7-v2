"""Un paso del ciclo de vida de una tarea en un PROCESO propio, contra un Redis real (lo usa test_m7_redis_real.py).

    python -m tests.m7_proceso URL PREFIJO crear [accion]      -> imprime el job_id
    python -m tests.m7_proceso URL PREFIJO procesar            -> un worker nuevo procesa un mensaje
    python -m tests.m7_proceso URL PREFIJO decidir JOB si|no   -> lo mismo que POST /approve
    python -m tests.m7_proceso URL PREFIJO checkpoint JOB      -> estado del checkpoint del hilo

Checkpointer `AsyncRedisSaver` y almacén reales; el modelo es el SIMULADO de los tests (sin claves ni red externa).
Cada invocación es un proceso nuevo: lo que sobrevive entre pasos está en Redis, no en memoria.
"""

import asyncio
import json
import os
import sys

from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from opentelemetry import trace
from redis.asyncio import Redis

from agent import build_tools, cargar_incidentes
from app.graph import build_task_graph
from app.hitl import EjecutorRedis
from app.schemas import DecisionRegistrada, SolicitudTarea, ahora
from app.store import Almacen
from app.worker import Componentes, Worker
from tests.m7_fakes import PREGUNTA, ModeloConUso
from tests.orquestador_fakes import RetrieverSimulado, equipo


async def principal(url: str, prefijo: str, paso: str, *args: str) -> object:
    redis = Redis.from_url(url)
    almacen, ejecutor = Almacen(redis, prefijo), EjecutorRedis(redis, prefijo)
    incidentes = cargar_incidentes()
    tools = build_tools(RetrieverSimulado(), incidentes)
    try:
        async with AsyncRedisSaver.from_conn_string(url) as saver:
            await saver.asetup()
            if paso == "crear":
                accion = args[0] if args else None
                trabajo = await almacen.crear(
                    SolicitudTarea(pregunta=PREGUNTA, accion=accion, incidente="INC-1042" if accion else None)
                )
                return trabajo.job_id
            if paso == "procesar":
                componentes = Componentes(
                    almacen=almacen,
                    checkpointer=saver,
                    tools=tools,
                    incidentes=dict(incidentes),
                    ejecutor=ejecutor,
                    fabrica_modelo=lambda: (ModeloConUso(politica=equipo()), None, "claude-haiku-4-5"),
                    tracer=trace.NoOpTracer(),
                )
                worker = Worker(componentes, f"proceso-{os.getpid()}")
                mensaje = await almacen.tomar(worker.id, espera_s=2)
                assert mensaje is not None
                trabajo = await worker.procesar(mensaje)
                return trabajo.model_dump(mode="json") if trabajo else None
            if paso == "decidir":
                job_id, aprobado = args[0], args[1] == "si"
                registrada = DecisionRegistrada(aprobado=aprobado, operador="oncall-1", decidido_en=ahora())
                trabajo = await almacen.transicionar(
                    job_id,
                    {"WAITING_APPROVAL"},
                    lambda t: t.con_estado("PENDING").model_copy(update={"decision": registrada}),
                    encolar=True,
                )
                return trabajo.estado
            if paso == "checkpoint":
                grafo = build_task_graph(ModeloConUso(politica=equipo()), tools, incidentes, ejecutor, saver)
                estado = await grafo.aget_state({"configurable": {"thread_id": args[0]}})
                return {
                    "next": list(estado.next),
                    "interrupts": len(estado.interrupts),
                    "checkpoint_id": estado.config["configurable"].get("checkpoint_id"),
                    "accion": (estado.values.get("accion") or {}).get("estado"),
                    "efecto": await ejecutor.efecto(args[0]),
                }
            raise SystemExit(f"paso desconocido: {paso}")
    finally:
        await redis.aclose()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(principal(*sys.argv[1:])), ensure_ascii=False))
