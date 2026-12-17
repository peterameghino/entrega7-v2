"""Estado compartido del orquestador multi-agente (Módulo 6) y contratos tipados de cada aporte.

El estado del grafo (`EstadoOrquestador`, que extiende `MessagesState`) guarda solo tipos básicos (dicts y listas):
así el checkpoint de SQLite se puede leer sin reconstruir clases propias. Cada artefacto se valida con su modelo
Pydantic antes de entrar al estado (`admitir`) y otra vez al leerlo (`leer`).

Propiedad: cada nodo escribe solo sus campos (`PROPIEDAD`); `graph.py` lo hace cumplir en cada actualización.
`contribuciones` es de solo agregado (reducer `operator.add`): ningún nodo puede borrar ni reescribir aportes ajenos.
"""

import operator
from typing import Annotated, Any, Literal, Self

from langgraph.graph import MessagesState
from langgraph.managed import RemainingSteps
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agent.schemas import Incidente

ESQUEMA_ESTADO = 2  # cambia si cambia la forma del estado: un hilo de otro esquema no se reanuda (v2: causas)

Agente = Literal["supervisor", "investigador", "analista", "validador", "sintetizador", "cierre"]
Destino = Literal["investigador", "analista", "sintetizador", "cierre"]
EstadoAporte = Literal["ok", "rechazado", "fallo"]
TipoResultado = Literal["validada", "evidencia_insuficiente", "limite", "fallo"]
# Por qué una regla determinista impuso el destino (None: se respetó la propuesta del modelo).
CausaRegla = Literal["sin_progreso", "tope", "presupuesto", "pasos", "decision_invalida", "no_admisible"]
# Por qué terminó la consulta. Distingue el cierre de dominio (evidencia insuficiente) de límites y fallos.
CausaCierre = Literal[
    "diagnostico_aprobado",  # validada
    "evidencia_insuficiente_declarada",  # el analista dijo que no alcanza y no queda progreso posible
    "sin_evidencia",  # la investigación no reunió evidencia utilizable
    "cierre_del_supervisor",  # el modelo eligió cerrar
    "tope",  # topes de delegaciones o de fallos por especialista
    "presupuesto",  # tope de solicitudes al LLM de la ejecución
    "pasos",  # pasos del grafo (recursion_limit)
    "decision_invalida",  # el supervisor no devolvió una decisión válida
    "control_final",  # el informe armado no pasó el control final
    "error",  # error del proveedor u otra excepción
    "interrumpida",  # el proceso murió y la consulta se cerró al recibir otra
]

ID_INCIDENTE_RE = r"^INC-[0-9]{4}$"
ID_FRAGMENTO_RE = r"^[\w.\-]+\.(?:md|txt)#[0-9]+$"
ID_FUENTE_RE = r"^(?:INC-[0-9]{4}|[\w.\-]+\.(?:md|txt)#[0-9]+)$"

Texto = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
IdIncidente = Annotated[str, StringConstraints(strip_whitespace=True, pattern=ID_INCIDENTE_RE)]
IdFragmento = Annotated[str, StringConstraints(strip_whitespace=True, pattern=ID_FRAGMENTO_RE)]
IdFuente = Annotated[str, StringConstraints(strip_whitespace=True, pattern=ID_FUENTE_RE)]


class _Contrato(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Investigación (dueño: investigador) ----------------------------------------------------------------------------


class LlamadaRegistrada(_Contrato):
    """Una llamada a herramienta de un especialista: qué pidió y qué estado devolvió (nunca el texto completo)."""

    ronda: int = Field(ge=1)
    herramienta: str
    argumentos: dict[str, Any]
    estado: str
    codigo_error: str | None = None


class IncidenteAtribuido(_Contrato):
    ronda: int = Field(ge=1)  # ronda de investigación que lo obtuvo
    incidente: Incidente


class FragmentoAtribuido(_Contrato):
    ronda: int = Field(ge=1)
    consulta: str  # la búsqueda que lo devolvió
    id: IdFragmento
    documento: str
    texto: str
    similitud: float | None


class ArtefactoInvestigacion(_Contrato):
    """Evidencia reunida por el investigador. Se arma desde los resultados reales de las herramientas, no desde el
    texto del modelo: `notas` es la explicación del investigador y no cuenta como evidencia."""

    consulta_id: str
    version: int = Field(ge=1)  # una por ronda de investigación; las rondas acumulan evidencia
    incidentes: list[IncidenteAtribuido] = Field(default_factory=list)
    fragmentos: list[FragmentoAtribuido] = Field(default_factory=list)
    llamadas: list[LlamadaRegistrada] = Field(default_factory=list)
    pendientes: list[str] = Field(default_factory=list)  # datos faltantes, ids inexistentes, búsquedas sin resultado
    nuevos_en_ultima_ronda: int = Field(ge=0)
    notas: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _ids_unicos(self) -> Self:
        incidentes = [i.incidente.id for i in self.incidentes]
        fragmentos = [f.id for f in self.fragmentos]
        if len(set(incidentes)) != len(incidentes) or len(set(fragmentos)) != len(fragmentos):
            raise ValueError("la evidencia no puede repetir ids")
        return self

    def incidente(self, id_: str) -> Incidente | None:
        return next((i.incidente for i in self.incidentes if i.incidente.id == id_), None)

    def fragmento(self, id_: str) -> FragmentoAtribuido | None:
        return next((f for f in self.fragmentos if f.id == id_), None)

    def ids(self) -> list[str]:
        return [i.incidente.id for i in self.incidentes] + [f.id for f in self.fragmentos]

    @property
    def tiene_evidencia(self) -> bool:
        return bool(self.incidentes or self.fragmentos)


# --- Diagnóstico (dueño: analista) ---------------------------------------------------------------------------------


class Observacion(_Contrato):
    texto: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=400)] = Field(
        description="Frase copiada palabra por palabra de sintomas, evidencia o cambios_recientes del incidente."
    )
    fuente: IdIncidente = Field(description="Id del incidente del que se copió la frase, por ejemplo INC-0000.")


class Hipotesis(_Contrato):
    texto: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=500)] = Field(
        description="Interpretación que explica las observaciones, redactada como probable, no como hecho."
    )
    fuentes: list[IdFuente] = Field(
        min_length=1, max_length=4, description="Ids de incidentes o fragmentos que la apoyan."
    )
    confianza: Literal["alta", "media", "baja"]


class Paso(_Contrato):
    texto: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=500)] = Field(
        description="Un paso que figura en el fragmento citado. Comandos solo copiados tal cual del fragmento."
    )
    fuente: IdFragmento = Field(description="Id del fragmento de runbook que contiene el paso.")


class Diagnostico(_Contrato):
    """Salida del analista. Separa observaciones (literales) de hipótesis (interpretación con su evidencia)."""

    observaciones: list[Observacion] = Field(default_factory=list, max_length=8)
    hipotesis: list[Hipotesis] = Field(default_factory=list, max_length=4)
    pasos: list[Paso] = Field(default_factory=list, max_length=6)
    limitaciones: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=300)]] = Field(
        default_factory=list, max_length=5
    )
    evidencia_suficiente: bool = Field(
        description="true solo si la evidencia alcanza para una causa probable y al menos un paso de un runbook."
    )
    faltantes: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=300)]] = Field(
        default_factory=list, max_length=4, description="Qué evidencia falta y conviene investigar (si no alcanza)."
    )

    @model_validator(mode="after")
    def _coherente(self) -> Self:
        if self.evidencia_suficiente and not (self.observaciones and self.hipotesis and self.pasos):
            raise ValueError("evidencia_suficiente exige observaciones, hipótesis y pasos")
        if not self.evidencia_suficiente and not self.faltantes:
            raise ValueError("si la evidencia no alcanza, faltantes debe decir qué falta")
        return self


class ArtefactoDiagnostico(_Contrato):
    consulta_id: str
    version: int = Field(ge=1)
    basado_en_investigacion: int = Field(ge=1)  # versión de la investigación que leyó el analista
    diagnostico: Diagnostico
    # Diagnósticos de esta consulta que declararon evidencia insuficiente, incluido este. Lo usa el supervisor para
    # no volver a delegar cuando no queda progreso posible.
    insuficientes_en_la_consulta: int = Field(default=0, ge=0)
    llamadas: list[LlamadaRegistrada] = Field(default_factory=list)


# --- Validación (dueño: validador) ---------------------------------------------------------------------------------


class Validacion(_Contrato):
    consulta_id: str
    diagnostico_version: int = Field(ge=1)
    investigacion_version: int = Field(ge=1)
    aprobado: bool
    problemas: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _coherente(self) -> Self:
        if self.aprobado == bool(self.problemas):
            raise ValueError("una validación aprobada no tiene problemas y una rechazada tiene al menos uno")
        return self


# --- Decisiones (dueño: supervisor) --------------------------------------------------------------------------------


class DecisionSupervisor(BaseModel):
    """Lo que devuelve el modelo del supervisor (salida estructurada)."""

    model_config = ConfigDict(extra="forbid")

    siguiente: Destino = Field(
        description="investigador: reunir evidencia; analista: diagnosticar o corregir el diagnóstico; sintetizador: "
        "respuesta final (solo con validación aprobada); cierre: terminar sin diagnóstico validado."
    )
    # Los topes de longitud son una protección contra salidas desbordadas, no un estilo: el modelo no cuenta caracteres
    # y una vez un motivo de ~400 caracteres rechazó dos decisiones válidas. La brevedad se pide en la descripción.
    motivo: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1500)] = Field(
        description="Por qué, en una o dos oraciones."
    )
    instruccion: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1500)] = Field(
        default="",
        description="Qué debe hacer el especialista elegido, en pocas oraciones (vacío para sintetizador o cierre).",
    )


class DecisionRegistrada(_Contrato):
    numero: int = Field(ge=1)
    propuesta: Destino | None  # None: el modelo no devolvió una decisión válida
    motivo: str
    instruccion: str
    destino: Destino  # el que se aplicó
    regla: str | None = None  # por qué una regla determinista cambió la propuesta (None si se respetó)
    causa: CausaRegla | None = None  # la misma razón, como código


# --- Aportes y resultado -------------------------------------------------------------------------------------------


class Contribucion(_Contrato):
    """Registro de solo agregado: quién aportó qué, en qué consulta y con qué resultado."""

    agente: Agente
    consulta_id: str
    accion: str
    estado: EstadoAporte
    version: int | None = None
    resumen: str = Field(max_length=600)


class ResultadoConsulta(_Contrato):
    tipo: TipoResultado
    causa: CausaCierre
    motivo: str
    fuentes: list[str] = Field(default_factory=list)
    incidentes: list[str] = Field(default_factory=list)
    investigacion_version: int | None = None
    diagnostico_version: int | None = None
    seleccion_por_defecto: bool = False  # el sintetizador no eligió y se usó el orden del diagnóstico


# --- Estado del grafo ----------------------------------------------------------------------------------------------


class EstadoOrquestador(MessagesState):
    """`messages` (conversación visible: preguntas y respuestas finales) más el trabajo de la consulta en curso.

    Los especialistas no escriben en `messages`: su razonamiento con herramientas queda en sus propios subgrafos y
    al estado compartido solo llega el artefacto validado. Los campos de trabajo se reinician en cada consulta.
    """

    esquema: int
    consulta_id: str
    consulta: str
    investigacion: dict[str, Any]  # ArtefactoInvestigacion ({} si no hay)
    diagnostico: dict[str, Any]  # ArtefactoDiagnostico
    validacion: dict[str, Any]  # Validacion
    decisiones: list[dict[str, Any]]  # DecisionRegistrada, en orden
    contribuciones: Annotated[list[dict[str, Any]], operator.add]  # Contribucion, todas las consultas del hilo
    resultado: dict[str, Any]  # ResultadoConsulta ({} hasta terminar)
    remaining_steps: RemainingSteps


PROPIEDAD: dict[Agente, frozenset[str]] = {
    "supervisor": frozenset({"decisiones", "contribuciones"}),
    "investigador": frozenset({"investigacion", "contribuciones"}),
    "analista": frozenset({"diagnostico", "contribuciones"}),
    "validador": frozenset({"validacion", "contribuciones"}),
    "sintetizador": frozenset({"messages", "resultado", "contribuciones"}),
    "cierre": frozenset({"messages", "resultado", "contribuciones"}),
}


def leer[T: BaseModel](estado: dict[str, Any], campo: str, modelo: type[T]) -> T | None:
    """El artefacto del campo, validado; None si está vacío. Un valor que no valida es un estado incompatible."""
    valor = estado.get(campo) or None
    return modelo.model_validate(valor) if valor else None


def admitir(artefacto: BaseModel) -> dict[str, Any]:
    """Valida de nuevo (round-trip) y serializa a tipos básicos antes de escribir en el estado."""
    datos = artefacto.model_dump(mode="json")
    type(artefacto).model_validate(datos)
    return datos


def contribucion(
    agente: Agente,
    consulta_id: str,
    accion: str,
    estado: EstadoAporte,
    resumen: str,
    version: int | None = None,
) -> list[dict[str, Any]]:
    aporte = Contribucion(
        agente=agente, consulta_id=consulta_id, accion=accion, estado=estado, resumen=resumen[:600], version=version
    )
    return [admitir(aporte)]


def investigacion_vigente(estado: dict[str, Any]) -> ArtefactoInvestigacion | None:
    """La investigación de la consulta en curso. Un artefacto de otra consulta se ignora (no se mezcla)."""
    artefacto = leer(estado, "investigacion", ArtefactoInvestigacion)
    return artefacto if artefacto and artefacto.consulta_id == estado["consulta_id"] else None


def diagnostico_vigente(estado: dict[str, Any]) -> ArtefactoDiagnostico | None:
    """El diagnóstico de esta consulta, solo si se basó en la investigación actual (si no, está desactualizado)."""
    artefacto = leer(estado, "diagnostico", ArtefactoDiagnostico)
    investigacion = investigacion_vigente(estado)
    if not artefacto or not investigacion or artefacto.consulta_id != estado["consulta_id"]:
        return None
    return artefacto if artefacto.basado_en_investigacion == investigacion.version else None


def validacion_vigente(estado: dict[str, Any]) -> Validacion | None:
    """La validación del diagnóstico y la investigación actuales (otra cualquiera está desactualizada)."""
    validacion = leer(estado, "validacion", Validacion)
    diagnostico = diagnostico_vigente(estado)
    if not validacion or not diagnostico or validacion.consulta_id != estado["consulta_id"]:
        return None
    vigente = (
        validacion.diagnostico_version == diagnostico.version
        and validacion.investigacion_version == diagnostico.basado_en_investigacion
    )
    return validacion if vigente else None
