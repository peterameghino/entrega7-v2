"""Interrupción controlada de Redis durante tareas activas (Módulo 7). Modelo SIMULADO, Redis real y DESCARTABLE.

    docker run -d --name m7-redis-interrupcion -p 127.0.0.1:6390:6379 redis:8.2 redis-server --appendonly yes
    python -m tests.m7_interrupcion --contenedor m7-redis-interrupcion --url redis://127.0.0.1:6390/0 \\
        --salida resultados/m7/interrupcion_redis.json
    docker rm -f -v m7-redis-interrupcion

Detiene y vuelve a arrancar ese contenedor (`docker stop` / `docker start`): nunca usar el Redis del stack ni uno con
datos. Worker, almacén, checkpointer (`AsyncRedisSaver`) y API son los reales; el equipo de agentes es el modelo
guionado de los tests (sin claves, sin red externa, sin costo). Tres casos:

A. corte breve mientras el modelo responde (ninguna escritura de la tarea cae en el corte): la tarea sigue y termina;
B. corte que alcanza un checkpoint de la tarea: termina en FAILED (`RedisNoDisponible`) en cuanto Redis vuelve, sin
   reintentarse sola, y el worker (latido y consumidor) sigue vivo y procesa la tarea siguiente;
C. la API durante el corte: `503` en `/health` y en `POST /tasks`, sin colgarse; al volver, `200` y `202`.
"""

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import httpx
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from opentelemetry import trace
from redis.asyncio import Redis

from agent import build_tools, cargar_incidentes
from app.hitl import EjecutorRedis
from app.main import crear_app
from app.schemas import SolicitudTarea, Trabajo
from app.store import Almacen
from app.worker import Componentes, Worker
from tests.m7_fakes import PREGUNTA, ModeloConUso
from tests.orquestador_fakes import RetrieverSimulado, equipo


class ModeloControlado(ModeloConUso):
    """Modelo guionado con demoras controladas desde afuera (uno nuevo por segmento, como en el worker real)."""

    control: ClassVar[dict[str, float]] = {"llamadas": 0, "primera_s": 0.0, "demora_s": 0.0}

    async def _agenerate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        c = self.control
        c["llamadas"] += 1
        await asyncio.sleep(c["primera_s"] if c["llamadas"] == 1 and c["primera_s"] else c["demora_s"])
        return await super()._agenerate(messages, *args, **kwargs)


class Registro(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lineas: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "app.worker":
            self.lineas.append(f"{record.levelname} {record.getMessage()}")


def docker(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True, timeout=60)


def utc() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


async def esperar(condicion: Any, limite_s: float, paso_s: float = 0.05) -> bool:
    fin = time.monotonic() + limite_s
    while time.monotonic() < fin:
        try:
            if await condicion():
                return True
        except Exception:  # Redis todavía no responde
            pass
        await asyncio.sleep(paso_s)
    return False


def resumen(trabajo: Trabajo) -> dict[str, Any]:
    return {
        "job_id": trabajo.job_id,
        "estado": trabajo.estado,
        "error": trabajo.error.model_dump() if trabajo.error else None,
        "diagnostico": (trabajo.resultado or {}).get("diagnostico", {}).get("tipo"),
        "llamadas_llm": trabajo.metricas.llamadas_llm,
        "tokens": [trabajo.metricas.tokens_entrada, trabajo.metricas.tokens_salida],
        "transiciones": [t.estado for t in trabajo.transiciones],
    }


async def principal(url: str, contenedor: str, prefijo: str) -> dict[str, Any]:
    registro = Registro()
    logging.getLogger("app.worker").addHandler(registro)
    redis = Redis.from_url(url)
    almacen = Almacen(redis, prefijo)
    incidentes = cargar_incidentes()
    control = ModeloControlado.control
    componentes_base: dict[str, Any] = {
        "almacen": almacen,
        "tools": build_tools(RetrieverSimulado(), incidentes),
        "incidentes": dict(incidentes),
        "ejecutor": EjecutorRedis(redis, prefijo),
        "tracer": trace.NoOpTracer(),
        "concurrencia": 1,
        "latido_s": 0.5,
        "vida_latido_s": 30,  # mayor que los cortes: nadie da por muerto al worker mientras Redis no está
        "reintento_redis_max_s": 1.0,
    }
    app = crear_app(almacen)
    app.state.almacen = almacen  # el transporte ASGI de httpx no ejecuta el lifespan
    cliente = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")
    salida: dict[str, Any] = {"redis": (await redis.info("server"))["redis_version"], "contenedor": contenedor}

    async def checkpoints(job_id: str) -> int:
        return len([k async for k in redis.scan_iter(match=f"checkpoint:{job_id}:*", count=500)])

    async def cortar(segundos: float, durante: Any = None) -> dict[str, Any]:
        corte: dict[str, Any] = {"detenido_en": utc()}
        t0 = time.monotonic()
        docker("stop", "-t", "1", contenedor)
        corte["detencion_s"] = round(time.monotonic() - t0, 2)
        if durante is not None:
            corte["durante"] = await durante()
        await asyncio.sleep(segundos)
        docker("start", contenedor)
        await esperar(redis.ping, 30)
        corte["vuelta_en"] = utc()
        corte["sin_redis_s"] = round(time.monotonic() - t0, 2)
        return corte

    async with AsyncRedisSaver.from_conn_string(url) as saver:
        await saver.asetup()
        worker = Worker(
            Componentes(
                checkpointer=saver,
                fabrica_modelo=lambda: (ModeloControlado(politica=equipo()), None, "claude-haiku-4-5"),
                **componentes_base,
            ),
            "w-interrupcion",
        )
        detener = asyncio.Event()
        corriendo = asyncio.create_task(worker.correr(detener))

        # A. corte breve durante la primera respuesta del modelo
        control.update(llamadas=0, primera_s=12.0, demora_s=0.0)
        a = await almacen.crear(SolicitudTarea(pregunta=PREGUNTA))
        await esperar(lambda: _en(almacen, a.job_id, {"RUNNING"}), 10)
        await esperar(lambda: _con_llamadas(control, 1), 10)
        corte_a = await cortar(1.0)
        await esperar(lambda: _en(almacen, a.job_id, {"DONE", "FAILED"}), 60)
        final_a = await almacen.obtener(a.job_id)
        salida["A_corte_mientras_responde_el_modelo"] = {
            "corte": corte_a,
            "tarea": resumen(final_a),
            "checkpoints": await checkpoints(a.job_id),  # leídos del Redis reiniciado
        }

        # B. corte que alcanza una escritura de checkpoint, con la API consultada durante el corte
        control.update(llamadas=0, primera_s=0.0, demora_s=0.3)
        b = await almacen.crear(SolicitudTarea(pregunta=PREGUNTA))
        await esperar(lambda: _en(almacen, b.job_id, {"RUNNING"}), 10)
        await esperar(lambda: _con_llamadas(control, 2), 10)
        antes = {"checkpoints": await checkpoints(b.job_id), "llamadas_llm": int(control["llamadas"])}

        async def api_sin_redis() -> dict[str, Any]:
            inicio = time.monotonic()
            salud = await cliente.get("/health")
            alta = await cliente.post("/tasks", json={"pregunta": PREGUNTA})
            return {
                "health": salud.status_code,
                "post_tasks": alta.status_code,
                "post_tasks_detalle": alta.json(),
                "respuesta_api_s": round(time.monotonic() - inicio, 2),
            }

        corte_b = await cortar(6.0, durante=api_sin_redis)
        await esperar(lambda: _en(almacen, b.job_id, {"DONE", "FAILED"}), 60)
        final_b = await almacen.obtener(b.job_id)
        procesando = await redis.llen(f"{prefijo}:procesando:{worker.id}")
        vivas = sorted(t.get_name() for t in asyncio.all_tasks() if t.get_name() in {"latido", "consumidor-0"})
        salida["B_corte_que_alcanza_un_checkpoint"] = {
            "corte": corte_b,
            "antes_del_corte": antes,
            "tarea": resumen(final_b),
            "checkpoints_despues": await checkpoints(b.job_id),
            "efecto": await componentes_base["ejecutor"].efecto(b.job_id),
            "mensajes_sin_liberar": procesando,
            "tareas_del_worker_vivas": vivas,
            "latido_vigente": bool(await redis.exists(f"{prefijo}:worker:{worker.id}")),
        }

        # La API y el worker después de la vuelta
        control.update(llamadas=0, primera_s=0.0, demora_s=0.0)
        alta = await cliente.post("/tasks", json={"pregunta": PREGUNTA})
        c = alta.json()["job_id"]
        await esperar(lambda: _en(almacen, c, {"DONE", "FAILED"}), 30)
        salida["C_despues_de_la_vuelta"] = {
            "health": (await cliente.get("/health")).status_code,
            "post_tasks": alta.status_code,
            "tarea_nueva": resumen(await almacen.obtener(c)),
        }
        detener.set()
        await asyncio.wait_for(corriendo, 15)

    await cliente.aclose()
    await redis.aclose()
    salida["registro_del_worker"] = registro.lineas
    return salida


async def _en(almacen: Almacen, job_id: str, estados: set[str]) -> bool:
    return (await almacen.obtener(job_id)).estado in estados


async def _con_llamadas(control: dict[str, float], n: int) -> bool:
    return control["llamadas"] >= n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contenedor", required=True, help="Contenedor DESCARTABLE de Redis que se detiene")
    parser.add_argument("--url", required=True, help="URL de ese Redis (p. ej. redis://127.0.0.1:6390/0)")
    parser.add_argument("--prefijo", default="interrupcion")
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    inicio = utc()
    datos = asyncio.run(principal(args.url, args.contenedor, args.prefijo))
    documento = {
        "descripcion": "Interrupción controlada de Redis con el worker, el checkpointer y la API reales",
        "modelo": "SIMULADO (equipo guionado de los tests, sin proveedor ni costo)",
        "inicio": inicio,
        "fin": utc(),
        **datos,
    }
    texto = json.dumps(documento, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.write_text(texto + "\n", encoding="utf-8")
    sys.stdout.write(texto + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
