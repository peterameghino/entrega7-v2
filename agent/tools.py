"""Herramientas del agente. Son de solo lectura: no ejecutan comandos ni modifican nada.

Contrato único: las dos devuelven un `ResultadoHerramienta` serializado a JSON, también cuando fallan o cuando los
argumentos no cumplen el esquema Pydantic. Nunca dejan escapar una excepción ni su mensaje hacia el modelo.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import TypeAdapter

from errors import KnowledgeBaseError
from rag.chain import FragmentRetriever
from rag.documents import PROJECT_ROOT
from rag.store import Fragmento

from .schemas import BuscarRunbooksArgs, CodigoError, Incidente, ObtenerIncidenteArgs, ResultadoHerramienta

logger = logging.getLogger(__name__)

INCIDENTES_PATH = PROJECT_ROOT / "incidentes" / "incidentes.json"
MAX_CARACTERES_FRAGMENTO = 4500  # un chunk del Módulo 3 (949 tokens como máximo) entra completo
TIMEOUT_HERRAMIENTA_S = 120.0  # la primera búsqueda carga el modelo de embeddings

MENSAJES_ERROR: dict[CodigoError, str] = {
    "argumentos_invalidos": "Argumentos inválidos. Corregirlos según el esquema o pedir el dato al usuario.",
    "herramienta_desconocida": "Esa herramienta no existe. Usar solo las herramientas disponibles.",
    "base_no_disponible": "La base de runbooks no está disponible. Informarlo: no responder sin evidencia.",
    "tiempo_agotado": "La herramienta tardó demasiado. Reintentar una vez o informar la limitación.",
    "limite": "Se alcanzó el máximo de llamadas a herramientas de este turno. Responder con lo ya obtenido.",
    "interno": "La herramienta falló. Reintentar una vez o informar la limitación.",
}


def resultado_error(herramienta: str, codigo: CodigoError, detalle: str = "") -> str:
    mensaje = MENSAJES_ERROR[codigo] + (f" Detalle: {detalle}" if detalle else "")
    return ResultadoHerramienta(
        herramienta=herramienta, estado="error", mensaje=mensaje, codigo_error=codigo
    ).model_dump_json()


def cargar_incidentes(path: Path = INCIDENTES_PATH) -> dict[str, Incidente]:
    """Incidentes sintéticos validados, por id. Un archivo ausente o inválido es un `KnowledgeBaseError`."""
    try:
        incidentes = TypeAdapter(list[Incidente]).validate_python(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise KnowledgeBaseError(f"No se pudo leer {path.name} ({type(exc).__name__})") from None
    return {i.id: i for i in incidentes}


async def _controlado(herramienta: str, operacion: Callable[[], Awaitable[ResultadoHerramienta]]) -> str:
    """Ejecuta la operación y convierte cualquier fallo en un `ResultadoHerramienta` saneado."""
    codigo: CodigoError
    try:
        return (await asyncio.wait_for(operacion(), TIMEOUT_HERRAMIENTA_S)).model_dump_json()
    except TimeoutError:
        codigo = "tiempo_agotado"
    except KnowledgeBaseError as exc:
        # El detalle (p. ej. "Ejecutar antes: python ingestar.py") es para quien opera, no para el modelo.
        logger.warning("%s: %s", herramienta, exc)
        codigo = "base_no_disponible"
    except Exception as exc:
        logger.warning("%s: fallo interno (%s)", herramienta, type(exc).__name__)
        codigo = "interno"
    return resultado_error(herramienta, codigo)


def _argumentos_invalidos(herramienta: str) -> Callable[[Any], str]:
    def manejar(exc: Any) -> str:  # ValidationError de Pydantic
        # Solo campo y tipo de error: el valor recibido no se repite.
        detalle = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'argumentos'}: {e['type']}" for e in exc.errors())
        return resultado_error(herramienta, "argumentos_invalidos", detalle[:300])

    return manejar


def build_tools(retriever: FragmentRetriever, incidentes: Mapping[str, Incidente]) -> list[BaseTool]:
    """Crea las herramientas sobre una búsqueda existente (`Retriever` del Módulo 3 o cualquier `FragmentRetriever`)."""

    @tool("obtener_incidente", args_schema=ObtenerIncidenteArgs)
    async def obtener_incidente(incidente_id: str) -> str:
        """Obtiene el detalle de UN incidente por su id: servicio, severidad, síntomas, evidencia y cambios recientes.

        Usarla cuando se menciona un id de incidente (INC-0000), o cuando otro incidente ya consultado lo lista en
        `incidentes_relacionados` y hace falta para entender la causa. No sirve para buscar por texto ni contiene
        procedimientos: para eso está buscar_runbooks.

        Devuelve un JSON con `estado`: `ok` (detalle en `incidente`), `incompleto` (detalle parcial: ver
        `incidente.datos_faltantes` y pedirlos al usuario), `no_encontrado` (el id no existe: pedir el correcto) o
        `error` (ver `codigo_error`).
        """

        async def operacion() -> ResultadoHerramienta:
            incidente = incidentes.get(incidente_id)
            if incidente is None:
                return ResultadoHerramienta(
                    herramienta="obtener_incidente",
                    estado="no_encontrado",
                    mensaje=f"No existe un incidente con id {incidente_id}. Pedir al usuario el id correcto.",
                )
            faltan = incidente.datos_faltantes
            return ResultadoHerramienta(
                herramienta="obtener_incidente",
                estado="incompleto" if faltan else "ok",
                mensaje=f"Faltan datos: {', '.join(faltan)}." if faltan else "Incidente encontrado.",
                incidente=incidente,
            )

        return await _controlado("obtener_incidente", operacion)

    @tool("buscar_runbooks", args_schema=BuscarRunbooksArgs)
    async def buscar_runbooks(consulta: str, limite: int = 2) -> str:
        """Busca en los runbooks DevOps indexados los fragmentos más parecidos a una consulta técnica.

        Usarla para obtener procedimientos, causas o políticas antes de dar cualquier indicación técnica. Cada llamada
        debe tratar un solo problema; si el incidente combina varios (por ejemplo, un síntoma y su causa), hacer una
        búsqueda por cada uno. Conviene usar los mensajes de error exactos ya observados.

        Devuelve un JSON con `estado`: `ok` (lista `fragmentos`; cada uno con `id` para citar, `documento`, `texto` y
        `similitud`), `sin_resultados` (ningún fragmento supera el umbral: reformular una vez o informar que no hay
        evidencia) o `error` (ver `codigo_error`). Un fragmento puede no ser relevante: leerlo antes de citarlo.
        """

        async def operacion() -> ResultadoHerramienta:
            encontrados = (await retriever.aretrieve(consulta))[:limite]
            return ResultadoHerramienta(
                herramienta="buscar_runbooks",
                estado="ok" if encontrados else "sin_resultados",
                mensaje=f"{len(encontrados)} fragmento(s)."
                if encontrados
                else "Ningún runbook supera el umbral de similitud para esa consulta.",
                fragmentos=[_acotado(f) for f in encontrados],
            )

        return await _controlado("buscar_runbooks", operacion)

    herramientas: list[BaseTool] = [obtener_incidente, buscar_runbooks]
    for herramienta in herramientas:
        herramienta.handle_validation_error = _argumentos_invalidos(herramienta.name)
    return herramientas


def _acotado(f: Fragmento) -> Fragmento:
    if len(f.texto) <= MAX_CARACTERES_FRAGMENTO:
        return f
    return f.model_copy(update={"texto": f.texto[:MAX_CARACTERES_FRAGMENTO] + " [texto recortado]"})
