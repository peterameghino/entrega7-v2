"""Cola y estado de las tareas en Redis (Módulo 7).

Claves (todas con el prefijo configurado, por defecto `devops-agent`):

- `<p>:trabajo:<job_id>`: el registro `Trabajo` en JSON (estado, resultado, métricas, transiciones).
- `<p>:cola`: lista de mensajes `{"job_id": ...}`; la API agrega por la izquierda y los workers toman por la derecha.
- `<p>:procesando:<worker>`: mensajes que un worker tomó y todavía no terminó (`BLMOVE` atómico desde la cola).
- `<p>:worker:<worker>`: latido con vencimiento; si falta, ese worker murió.

Garantías:

- Crear una tarea guarda el registro y la encola en una sola transacción (`MULTI`): nunca hay una sin la otra.
- Cada cambio de estado se hace con `WATCH`/`MULTI` y verifica el estado de origen: dos workers, dos aprobaciones o una
  aprobación y una recuperación concurrentes no pueden aplicar la misma transición dos veces.
- Un mensaje duplicado es inofensivo: el worker solo ejecuta una tarea que pasa de PENDING a RUNNING.
- Recuperación: los mensajes de un worker sin latido se revisan; una tarea que quedó en RUNNING pasa a FAILED con un
  error explícito (no se reintenta sola: repetiría solicitudes pagas) y una que seguía en PENDING vuelve a la cola.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import WatchError

from app.schemas import ErrorSeguro, EstadoTrabajo, SolicitudTarea, Trabajo, Transicion, ahora


class TrabajoNoEncontrado(LookupError):
    pass


class TransicionInvalida(RuntimeError):
    """El estado actual de la tarea no admite la transición pedida."""

    def __init__(self, actual: Trabajo) -> None:
        super().__init__(f"la tarea está en {actual.estado}")
        self.actual = actual


@dataclass
class Recuperacion:
    fallidas: list[str] = field(default_factory=list)
    reencoladas: list[str] = field(default_factory=list)


MENSAJE_INTERRUMPIDA = (
    "El worker que ejecutaba la tarea se detuvo antes de terminarla. No se reintenta automáticamente para no repetir "
    "solicitudes al modelo; crear una tarea nueva."
)


class Almacen:
    def __init__(self, redis: Redis, prefijo: str = "devops-agent") -> None:
        self.r = redis
        self.p = prefijo

    # --- claves ----------------------------------------------------------------------------------------------------

    def clave(self, job_id: str) -> str:
        return f"{self.p}:trabajo:{job_id}"

    @property
    def cola(self) -> str:
        return f"{self.p}:cola"

    def procesando(self, worker: str) -> str:
        return f"{self.p}:procesando:{worker}"

    def latido(self, worker: str) -> str:
        return f"{self.p}:worker:{worker}"

    # --- operaciones -----------------------------------------------------------------------------------------------

    async def crear(self, solicitud: SolicitudTarea) -> Trabajo:
        momento = ahora()
        trabajo = Trabajo(
            job_id=uuid4().hex,
            estado="PENDING",
            creado_en=momento,
            actualizado_en=momento,
            solicitud=solicitud,
            transiciones=[Transicion(estado="PENDING", en=momento)],
        )
        async with self.r.pipeline(transaction=True) as tx:
            tx.set(self.clave(trabajo.job_id), trabajo.model_dump_json())
            tx.lpush(self.cola, _mensaje(trabajo.job_id))
            await tx.execute()
        return trabajo

    async def obtener(self, job_id: str) -> Trabajo:
        raw = await self.r.get(self.clave(job_id))
        if raw is None:
            raise TrabajoNoEncontrado(job_id)
        return Trabajo.model_validate_json(raw)

    async def transicionar(
        self,
        job_id: str,
        desde: set[EstadoTrabajo],
        cambio: Callable[[Trabajo], Trabajo],
        *,
        encolar: bool = False,
    ) -> Trabajo:
        """Aplica `cambio` solo si la tarea está en uno de los estados `desde` (atómico frente a otros clientes)."""
        clave = self.clave(job_id)
        async with self.r.pipeline(transaction=True) as tx:
            while True:
                try:
                    await tx.watch(clave)
                    raw = await tx.get(clave)
                    if raw is None:
                        raise TrabajoNoEncontrado(job_id)
                    actual = Trabajo.model_validate_json(raw)
                    if actual.estado not in desde:
                        raise TransicionInvalida(actual)
                    nuevo = cambio(actual)
                    tx.multi()
                    tx.set(clave, nuevo.model_dump_json())
                    if encolar:
                        tx.lpush(self.cola, _mensaje(job_id))
                    await tx.execute()
                    return nuevo
                except WatchError:
                    continue

    async def tomar(self, worker: str, espera_s: int) -> str | None:
        """Mueve atómicamente el próximo mensaje de la cola a la lista del worker (None si no hubo en `espera_s`)."""
        raw = await self.r.blmove(self.cola, self.procesando(worker), espera_s, "RIGHT", "LEFT")
        return None if raw is None else _texto(raw)

    async def liberar(self, worker: str, mensaje: str) -> None:
        await self.r.lrem(self.procesando(worker), 1, mensaje)

    async def latir(self, worker: str, vida_s: int) -> None:
        await self.r.set(self.latido(worker), ahora(), ex=vida_s)

    async def retirar(self, worker: str) -> None:
        await self.r.delete(self.latido(worker))

    async def en_cola(self) -> int:
        return int(await self.r.llen(self.cola))

    async def workers_activos(self) -> int:
        return len([k async for k in self.r.scan_iter(match=self.latido("*"))])

    async def recuperar_huerfanos(self, propio: str) -> Recuperacion:
        """Revisa los mensajes tomados por workers sin latido (muertos) y los resuelve sin dejar tareas colgadas."""
        resultado = Recuperacion()
        prefijo = self.procesando("")
        async for clave_lista in self.r.scan_iter(match=self.procesando("*")):
            nombre = _texto(clave_lista)
            worker = nombre[len(prefijo) :]
            if worker == propio or await self.r.exists(self.latido(worker)):
                continue
            for raw in await self.r.lrange(nombre, 0, -1):
                mensaje = _texto(raw)
                job_id = json.loads(mensaje)["job_id"]
                try:
                    await self.transicionar(
                        job_id,
                        {"RUNNING"},
                        lambda t: fallida(t, ErrorSeguro(tipo="WorkerInterrumpido", mensaje=MENSAJE_INTERRUMPIDA)),
                    )
                    resultado.fallidas.append(job_id)
                except TransicionInvalida as exc:
                    if exc.actual.estado == "PENDING":  # tomada pero nunca empezada: se puede ejecutar
                        await self.r.rpush(self.cola, mensaje)
                        resultado.reencoladas.append(job_id)
                except TrabajoNoEncontrado:
                    pass
                await self.r.lrem(nombre, 1, mensaje)
        return resultado


def fallida(trabajo: Trabajo, error: ErrorSeguro) -> Trabajo:
    return trabajo.con_estado("FAILED", error.tipo).model_copy(update={"error": error, "worker": None})


def _mensaje(job_id: str) -> str:
    return json.dumps({"job_id": job_id})


def _texto(valor: Any) -> str:
    return valor.decode() if isinstance(valor, bytes) else str(valor)
