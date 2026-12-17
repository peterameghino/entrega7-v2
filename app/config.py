"""Configuración del servicio (Módulo 7) desde variables de entorno. Sin credenciales: las claves del LLM las lee
`config.load_config()` del Módulo 1 solo en el worker."""

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from errors import ConfigurationError
from orquestador import MAX_LLAMADAS_LLM
from rag.store import CHROMA_DIR

HOSTS_TELEMETRIA_POR_DEFECTO = ("127.0.0.1", "localhost", "::1", "phoenix")


class Ajustes(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    redis_url: str = "redis://127.0.0.1:6379/0"
    prefijo: str = Field(default="devops-agent", pattern=r"^[a-z0-9-]{1,32}$")  # prefijo de las claves en Redis
    concurrencia: int = Field(default=3, ge=1, le=10)  # tareas simultáneas por worker
    max_llamadas_llm: int = Field(default=MAX_LLAMADAS_LLM, ge=1, le=100)  # por segmento de ejecución
    latido_s: float = Field(default=5.0, gt=0, le=60)  # el worker renueva su presencia con este período
    vida_latido_s: int = Field(default=20, ge=2, le=600)  # sin renovación durante este tiempo, el worker murió
    phoenix_endpoint: str | None = None  # p. ej. http://127.0.0.1:6006/v1/traces; vacío = sin trazas
    phoenix_proyecto: str = Field(default="devops-agent-m7", min_length=1, max_length=100)
    hosts_telemetria: tuple[str, ...] = HOSTS_TELEMETRIA_POR_DEFECTO
    db_dir: Path = CHROMA_DIR


_VARIABLES = {
    "REDIS_URL": "redis_url",
    "REDIS_PREFIX": "prefijo",
    "WORKER_CONCURRENCY": "concurrencia",
    "WORKER_MAX_LLM_CALLS": "max_llamadas_llm",
    "PHOENIX_COLLECTOR_ENDPOINT": "phoenix_endpoint",
    "PHOENIX_PROJECT_NAME": "phoenix_proyecto",
    "CHROMA_DIR": "db_dir",
}


def cargar_ajustes(entorno: dict[str, str] | None = None) -> Ajustes:
    """Ajustes desde el entorno (o un dict, en los tests). Una variable vacía usa el valor por defecto."""
    origen = os.environ if entorno is None else entorno
    valores: dict[str, object] = {campo: v for var, campo in _VARIABLES.items() if (v := origen.get(var, "").strip())}
    if hosts := origen.get("TELEMETRY_ALLOWED_HOSTS", "").strip():
        valores["hosts_telemetria"] = tuple(h.strip() for h in hosts.split(",") if h.strip())
    try:
        return Ajustes.model_validate(valores)
    except ValidationError as exc:
        detalle = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False))
        raise ConfigurationError(f"Configuración del servicio inválida: {detalle}") from None
