"""Cortes de Redis durante el trabajo del worker (Módulo 7). Deterministas: el corte se simula sobre fakeredis y el
checkpointer en memoria; el corte con un Redis real está en `tests/m7_interrupcion.py`.
"""

import asyncio
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from redis.exceptions import ConnectionError as RedisConnectionError
from redisvl.exceptions import RedisVLError

from app.worker import error_seguro, es_corte_de_redis
from tests.m7_fakes import Entorno


class Corte:
    """Mientras `activo`, las operaciones de Redis del almacén (y, si se pide, del checkpointer) fallan."""

    def __init__(self, entorno: Entorno, *, checkpoints: bool = False) -> None:
        self.activo = False
        self.fallas = 0
        for nombre in ("latir", "recuperar_huerfanos", "tomar", "transicionar", "liberar"):
            setattr(entorno.almacen, nombre, self._envolver(getattr(entorno.almacen, nombre)))
        if checkpoints:
            entorno.checkpointer = SaverCortable(self)

    def _envolver(self, original: Any) -> Any:
        async def envuelta(*args: Any, **kwargs: Any) -> Any:
            self.comprobar()
            return await original(*args, **kwargs)

        return envuelta

    def comprobar(self) -> None:
        if self.activo:
            self.fallas += 1
            raise RedisConnectionError("Error 111 connecting to redis:6379. Connection refused.")


class SaverCortable(InMemorySaver):
    def __init__(self, corte: Corte) -> None:
        super().__init__()
        self.corte = corte

    async def aput(self, *args: Any, **kwargs: Any) -> Any:
        try:
            self.corte.comprobar()
        except RedisConnectionError as exc:  # como lo hace el checkpointer real: redisvl envuelve el error
            raise RedisVLError("Error while loading data to Redis") from exc
        return await super().aput(*args, **kwargs)


async def esperar(condicion: Any, limite_s: float = 5.0) -> bool:
    for _ in range(int(limite_s / 0.02)):
        if await condicion():
            return True
        await asyncio.sleep(0.02)
    return False


def test_a_lost_redis_connection_is_recognised_through_wrapped_errors():
    try:
        try:
            raise RedisConnectionError("Connection refused")
        except RedisConnectionError as exc:
            raise RedisVLError("Error while loading data to Redis") from exc
    except RedisVLError as envuelto:
        assert es_corte_de_redis(envuelto)
        seguro = error_seguro(envuelto, None)
    assert seguro.tipo == "RedisNoDisponible" and "Redis" in seguro.mensaje
    assert not es_corte_de_redis(ValueError("x")) and error_seguro(ValueError("x"), None).tipo == "ValueError"


async def test_heartbeat_and_consumers_survive_a_redis_outage():
    entorno = Entorno()
    corte = Corte(entorno)
    worker = entorno.worker("w1")
    worker.c.reintento_redis_max_s = 0.05
    detener = asyncio.Event()
    corriendo = asyncio.create_task(worker.correr(detener))
    await asyncio.sleep(0.1)
    corte.activo = True
    await asyncio.sleep(0.4)  # varios latidos y varias tomas fallan durante el corte
    assert corte.fallas >= 4 and not corriendo.done()
    corte.activo = False
    await entorno.redis.delete(entorno.almacen.latido("w1"))
    assert await esperar(lambda: entorno.redis.exists(entorno.almacen.latido("w1")))  # el latido sigue vivo
    creado = await entorno.crear()  # y los consumidores también
    assert await esperar(lambda: _estado(entorno, creado.job_id, "DONE"))
    detener.set()
    await corriendo


async def test_an_outage_that_hits_a_checkpoint_fails_the_job_safely_once_redis_returns():
    entorno = Entorno(demora_s=0.05)
    corte = Corte(entorno, checkpoints=True)
    worker = entorno.worker("w1")
    worker.c.reintento_redis_max_s = 0.05
    creado = await entorno.crear(accion="anotar_incidente", incidente="INC-1042")
    mensaje = await entorno.almacen.tomar(worker.id, espera_s=1)
    assert mensaje is not None
    procesando = asyncio.create_task(worker.procesar(mensaje))
    assert await esperar(lambda: _estado(entorno, creado.job_id, "RUNNING"))
    await asyncio.sleep(0.15)
    corte.activo = True  # el próximo checkpoint falla, y también guardar el error mientras dure el corte
    await asyncio.sleep(0.4)
    assert not procesando.done()  # el worker espera a Redis para cerrar la tarea; no la deja RUNNING
    corte.activo = False
    final = await asyncio.wait_for(procesando, 5)
    assert final is not None and final.estado == "FAILED"
    assert final.error is not None and final.error.tipo == "RedisNoDisponible"
    assert [t.estado for t in final.transiciones] == ["PENDING", "RUNNING", "FAILED"]  # no se reintentó sola
    assert await entorno.ejecutor.efecto(creado.job_id) is None
    assert await entorno.redis.llen(entorno.almacen.procesando(worker.id)) == 0  # mensaje liberado al volver


async def _estado(entorno: Entorno, job_id: str, estado: str) -> bool:
    return (await entorno.almacen.obtener(job_id)).estado == estado
