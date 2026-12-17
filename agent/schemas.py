"""Contratos del agente: incidente sintético, entrada y salida de las herramientas y resultado de un turno."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from rag.store import Fragmento

MAX_FRAGMENTOS = 3

IncidenteId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^INC-[0-9]{4}$")]


class Incidente(BaseModel):
    """Un incidente de `incidentes/incidentes.json`. Son datos sintéticos: no provienen de un sistema real."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: IncidenteId
    titulo: str
    servicio: str
    entorno: str
    severidad: Literal["SEV1", "SEV2", "SEV3", "SEV4"]
    estado: Literal["abierto", "mitigado", "cerrado"]
    inicio_utc: str
    sintomas: list[str]
    evidencia: list[str]
    cambios_recientes: list[str]
    incidentes_relacionados: list[IncidenteId]
    datos_faltantes: list[str]


# --- Entradas de las herramientas (el modelo las ve como JSON Schema) ----------------------------------------------


class ObtenerIncidenteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incidente_id: IncidenteId = Field(description="Id exacto del incidente, con el formato INC-0000. No inventarlo.")


class BuscarRunbooksArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    consulta: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)] = Field(
        description="Un solo problema técnico por consulta: síntoma, mensaje de error exacto o componente."
    )
    limite: int = Field(
        default=2, ge=1, le=MAX_FRAGMENTOS, description="Máximo de fragmentos a devolver (1 a 3, por defecto 2)."
    )


# --- Salida de las herramientas ------------------------------------------------------------------------------------

EstadoResultado = Literal["ok", "incompleto", "no_encontrado", "sin_resultados", "error"]
CodigoError = Literal[
    "argumentos_invalidos", "herramienta_desconocida", "base_no_disponible", "tiempo_agotado", "limite", "interno"
]


class ResultadoHerramienta(BaseModel):
    """Salida de TODAS las herramientas, en éxito y en error: el modelo siempre recibe este mismo JSON.

    - `ok` / `incompleto`: hay datos (`incidente` o `fragmentos`). `incompleto`: al incidente le faltan datos.
    - `no_encontrado` / `sin_resultados`: la consulta fue válida y no hay datos.
    - `error`: la herramienta falló; `codigo_error` dice por qué. Nunca incluye excepciones, rutas ni credenciales.
    """

    model_config = ConfigDict(extra="forbid")

    herramienta: str
    estado: EstadoResultado
    mensaje: str = Field(description="Explicación y sugerencia para el siguiente paso.")
    incidente: Incidente | None = None
    fragmentos: list[Fragmento] = Field(default_factory=list)
    codigo_error: CodigoError | None = None

    @model_validator(mode="after")
    def _consistente(self) -> Self:
        con_datos = self.incidente is not None or bool(self.fragmentos)
        if con_datos != (self.estado in ("ok", "incompleto")):
            raise ValueError("solo los estados ok e incompleto llevan datos")
        if (self.codigo_error is not None) != (self.estado == "error"):
            raise ValueError("codigo_error es obligatorio en un error y no se admite en otro estado")
        return self


# --- Resultado de un turno -----------------------------------------------------------------------------------------

TipoRespuesta = Literal["fundamentada", "solo_incidente", "abstencion", "directa", "limite", "fallo"]


class ResultadoTurno(BaseModel):
    """Lo que verificó el grafo sobre la respuesta final de un turno.

    - `fundamentada`: cita al menos un fragmento de runbook devuelto por una herramienta en este hilo.
    - `solo_incidente`: cita solo incidentes consultados.
    - `abstencion`: se buscó y no hay evidencia suficiente (o las citas no se pudieron corregir).
    - `directa`: sin fuentes (saludo, aclaración, pregunta sobre la conversación). No está respaldada por runbooks.
    - `limite`: se agotaron los pasos. `fallo`: el turno terminó con un error controlado.
    """

    tipo: TipoRespuesta
    fuentes: list[str] = Field(default_factory=list)
    incidentes: list[str] = Field(default_factory=list)
    correcciones: int = 0
