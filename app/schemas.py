"""Contratos Pydantic de la API y del registro de cada tarea (Módulo 7).

Ciclo de vida de una tarea (`EstadoTrabajo`):

    PENDING -> RUNNING -> DONE                       (sin acción crítica: diagnóstico y, si corresponde, acción leve)
                       -> WAITING_APPROVAL -> PENDING -> RUNNING -> DONE      (aprobada: se ejecuta la acción simulada)
                                                                -> REJECTED  (rechazada: la acción no se ejecuta)
                       -> FAILED                     (error técnico; nunca un resultado de dominio)

`DONE` incluye los cierres de dominio del orquestador (evidencia insuficiente, límites acotados): el detalle está en
`resultado.diagnostico.tipo`. `FAILED` es solo para excepciones técnicas, con un error saneado.
"""

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, model_validator

from rag.chain import MAX_QUESTION_CHARS
from state import ID_INCIDENTE_RE

EstadoTrabajo = Literal["PENDING", "RUNNING", "WAITING_APPROVAL", "DONE", "FAILED", "REJECTED"]
ESTADOS_FINALES: frozenset[str] = frozenset({"DONE", "FAILED", "REJECTED"})
AccionId = Literal["anotar_incidente", "reiniciar_despliegue", "rollback_despliegue"]
JOB_ID_RE = r"^[0-9a-f]{32}$"

JobId = Annotated[str, StringConstraints(pattern=JOB_ID_RE)]
Pregunta = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)]
Operador = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9._-]{1,64}$")]


def ahora() -> str:
    """Marca de tiempo UTC con milisegundos (ISO 8601)."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ms_entre(inicio: str | None, fin: str | None) -> float | None:
    if not inicio or not fin:
        return None
    a = datetime.fromisoformat(inicio.replace("Z", "+00:00"))
    b = datetime.fromisoformat(fin.replace("Z", "+00:00"))
    return round((b - a).total_seconds() * 1000, 1)


class _Contrato(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Entrada --------------------------------------------------------------------------------------------------------


class SolicitudTarea(_Contrato):
    """Una tarea para el equipo de agentes. `accion` (opcional) pide además una remediación SIMULADA sobre el servicio
    del `incidente`: la política de riesgo decide si necesita aprobación humana."""

    pregunta: Pregunta = Field(examples=["Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos."])
    accion: AccionId | None = Field(default=None, description="Acción simulada a proponer después del diagnóstico.")
    incidente: Annotated[str, StringConstraints(pattern=ID_INCIDENTE_RE)] | None = Field(
        default=None, description="Incidente sobre cuyo servicio actuaría la acción (obligatorio si hay acción)."
    )

    @model_validator(mode="after")
    def _accion_con_incidente(self) -> Self:
        if self.accion is not None and self.incidente is None:
            raise ValueError("una acción necesita el incidente sobre el que actuaría")
        return self


class DecisionAprobacion(_Contrato):
    """Decisión humana sobre la acción crítica propuesta. `aprobado` debe ser un booleano JSON (no "true")."""

    aprobado: StrictBool
    operador: Operador = Field(description="Quién decide (identificador libre, sin espacios).")
    comentario: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] | None = None


class DecisionRegistrada(DecisionAprobacion):
    decidido_en: str


# --- Salida ---------------------------------------------------------------------------------------------------------


class ErrorSeguro(_Contrato):
    """Error técnico saneado: tipo y mensaje sin credenciales ni contenido del modelo."""

    tipo: str
    mensaje: str


class Segmento(_Contrato):
    """Un tramo de ejecución en el worker (la ejecución inicial o la reanudación tras la aprobación)."""

    fase: Literal["ejecucion", "reanudacion"]
    worker: str
    inicio: str
    fin: str | None = None
    duracion_ms: float | None = None
    trace_id: str | None = None
    llamadas_llm: int = 0
    llamadas_por_agente: dict[str, int] = Field(default_factory=dict)
    errores_llm: int = 0  # solicitudes fallidas (cada una se reintenta o termina la consulta)
    tokens_entrada: int = 0
    tokens_salida: int = 0
    costo_estimado_usd: float | None = None


class Metricas(_Contrato):
    """Tiempos separados: espera en cola, ejecución del grafo y espera de la aprobación humana. La latencia de
    aceptación HTTP la mide el cliente (y el encabezado `Server-Timing` de POST /tasks)."""

    espera_en_cola_ms: float | None = None  # desde la aceptación hasta que un worker la toma
    ejecucion_ms: float | None = None  # suma de los segmentos (grafo; excluye cola y aprobación)
    espera_aprobacion_ms: float | None = None  # desde la pausa hasta la decisión humana
    espera_reanudacion_ms: float | None = None  # desde la decisión hasta que un worker reanuda
    total_ms: float | None = None  # desde la aceptación hasta el estado final
    llamadas_llm: int = 0
    tokens_entrada: int = 0
    tokens_salida: int = 0
    costo_estimado_usd: float | None = None
    segmentos: list[Segmento] = Field(default_factory=list)


class Transicion(_Contrato):
    estado: EstadoTrabajo
    en: str
    detalle: str | None = None


class Trabajo(_Contrato):
    """Registro persistido de una tarea (también es la respuesta de GET /tasks/{job_id})."""

    job_id: JobId
    estado: EstadoTrabajo
    creado_en: str
    actualizado_en: str
    solicitud: SolicitudTarea
    worker: str | None = None  # worker que la ejecuta (solo en RUNNING)
    resultado: dict[str, Any] | None = None  # respuesta, diagnóstico, riesgo y acción (al terminar)
    aprobacion: dict[str, Any] | None = None  # contexto de la acción propuesta (WAITING_APPROVAL y después)
    decision: DecisionRegistrada | None = None
    error: ErrorSeguro | None = None
    esperando_desde: str | None = None
    metricas: Metricas = Field(default_factory=Metricas)
    transiciones: list[Transicion] = Field(default_factory=list)

    def con_estado(self, estado: EstadoTrabajo, detalle: str | None = None) -> "Trabajo":
        momento = ahora()
        return self.model_copy(
            update={
                "estado": estado,
                "actualizado_en": momento,
                "transiciones": [*self.transiciones, Transicion(estado=estado, en=momento, detalle=detalle)],
            }
        )


class TareaAceptada(_Contrato):
    job_id: JobId
    estado: Literal["PENDING"]
    creado_en: str
    estado_url: str


class Salud(_Contrato):
    estado: Literal["ok", "degradado"]
    redis: bool
    en_cola: int | None = None
    workers_activos: int | None = None


class ErrorApi(_Contrato):
    detail: str
    estado_actual: EstadoTrabajo | None = None
