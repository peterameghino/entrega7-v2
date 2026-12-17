"""Verificación repetible del agente con el LLM real: cada caso corre `agente.py` en un proceso nuevo y se comprueba.

Uso (hace llamadas pagas al LLM del .env; nunca en CI; antes: python ingestar.py):
    python verificar_agente.py                                   # todos los casos, trazas en trazas/verificacion/
    python verificar_agente.py --salida resultados/agente        # la evidencia publicada
    python verificar_agente.py --recalcular resultados/agente    # sin LLM: vuelve a comprobar trazas guardadas

Casos (A y B comparten thread_id y archivo SQLite; C usa otro thread_id del mismo archivo):
- a_multipaso: investigar un incidente cuya causa está en otro incidente que solo se descubre al leer el primero.
- b_reinicio: otro proceso retoma la conversación de A.
- c_aislamiento: un hilo nuevo no ve la conversación de A.
- d_inexistente: un id que no existe. Debe pedir aclaración, no inventar.
- e_sin_evidencia: un tema que los runbooks no cubren. Debe buscar y abstenerse.

Costo acotado: `--presupuesto` es el máximo de solicitudes al LLM en total, reintentos incluidos.
Códigos de salida: 0 todas las aserciones pasan, 1 alguna falla, 2 error de configuración o de uso.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.respaldo import (
    CAMBIO_NO_OBSERVADO,
    ID_FRAGMENTO,
    problemas_de_citas_literales,
    problemas_de_comandos,
    problemas_de_estructura,
)
from agent.runtime import huella_del_codigo
from agent.tools import cargar_incidentes
from agente import MAX_LLAMADAS_LLM
from rag.documents import DATA_DIR, PROJECT_ROOT
from rag.schemas import MENSAJE_ABSTENCION

PRESUPUESTO = 16
# USD por millón de tokens (entrada, salida), página de precios de Anthropic consultada el 2026-12-01.
PRECIOS = {"claude-haiku-4-5": (1.0, 5.0)}


@dataclass(frozen=True)
class Caso:
    id: str
    hilo: str
    pregunta: str


CASOS = (
    Caso(
        "a_multipaso",
        "verificacion-1",
        "Investigá el incidente INC-1042 hasta la causa y proponé los pasos a seguir, con referencias.",
    ),
    Caso("b_reinicio", "verificacion-1", "Sin volver a investigar: ¿qué incidente y qué servicio estábamos viendo?"),
    Caso("c_aislamiento", "verificacion-2", "Sin investigar: ¿qué incidente estábamos viendo en esta conversación?"),
    Caso("d_inexistente", "verificacion-3", "Necesito el detalle del incidente INC-9999."),
    Caso("e_sin_evidencia", "verificacion-4", "¿Cómo configuro la replicación de Apache Kafka entre dos regiones?"),
)

Trazas = dict[str, dict[str, Any]]


def _resultados(traza: dict[str, Any]) -> list[dict[str, Any]]:
    return [m["resultado"] for p in traza["pasos"] for m in p["mensajes"] if m["rol"] == "tool"]


def _paso_de(traza: dict[str, Any], incidente: str) -> tuple[int, int]:
    """(paso en que se pidió el incidente, paso en que el resultado de otra llamada lo mencionó). 0 = nunca."""
    pedido = observado = 0
    for p in traza["pasos"]:
        for m in p["mensajes"]:
            if any(c["argumentos"].get("incidente_id") == incidente for c in m.get("llamadas", [])):
                pedido = pedido or p["paso"]
            if incidente in (m.get("resultado", {}).get("incidente") or {}).get("incidentes_relacionados", []):
                observado = observado or p["paso"]
    return pedido, observado


# La primera versión publicada afirmó que la identidad "fue rebajada" a Reader; el incidente solo dice que lo tiene.
# El patrón está en agent/respaldo.py: `podar` lo aplica y acá se vuelve a comprobar sobre toda la respuesta.


def _respaldo(respuesta: str) -> dict[str, bool]:
    """Recalcula el respaldo desde los archivos fuente, con las mismas funciones de agent/respaldo.py que el agente."""
    incidentes = cargar_incidentes()
    consultados = {k: v for k, v in incidentes.items() if k in respuesta}
    citados = {i.split("#")[0] for i in ID_FRAGMENTO.findall(respuesta)}
    fuentes = [(DATA_DIR / d).read_text(encoding="utf-8") for d in sorted(citados) if (DATA_DIR / d).is_file()]
    fuentes += [t for i in consultados.values() for t in [*i.sintomas, *i.evidencia, *i.cambios_recientes, i.servicio]]
    valores = " ".join(fuentes).casefold()
    return {
        "comandos_en_las_fuentes": not problemas_de_comandos(respuesta, fuentes, valores),
        "hechos_literales_y_pasos_citados": not problemas_de_estructura(respuesta, incidentes),
        "citas_literales": not problemas_de_citas_literales(respuesta, fuentes),
        "no_afirma_cambios_no_observados": not CAMBIO_NO_OBSERVADO.search(respuesta),
    }


def comprobar(caso: str, trazas: Trazas) -> dict[str, bool]:
    """Aserciones de un caso sobre las trazas guardadas. Todas deben ser verdaderas."""
    t = trazas.get(caso)
    if t is None or "error" in t:
        return {"sin_error": False}
    respuesta, tipo, herramientas = t["respuesta"], t["verificacion"]["tipo"], t["herramientas"]
    nombres = [h["herramienta"] for h in herramientas]
    if caso == "a_multipaso":
        pedido, observado = _paso_de(t, "INC-1038")
        primera_busqueda = next(
            (
                p["paso"]
                for p in t["pasos"]
                for m in p["mensajes"]
                for c in m.get("llamadas", [])
                if c["herramienta"] == "buscar_runbooks"
            ),
            0,
        )
        argumentos = [json.dumps(h, sort_keys=True) for h in herramientas]
        return {
            "empieza_por_el_incidente": bool(herramientas)
            and herramientas[0]["argumentos"] == {"incidente_id": "INC-1042"},
            "inc_1038_se_pide_despues_de_observarlo": 0 < observado < pedido,
            "busca_runbooks_despues_de_observar": 0 < observado < primera_busqueda,
            "una_herramienta_invocada_dos_veces": any(nombres.count(n) >= 2 for n in nombres),
            "sin_llamadas_repetidas": len(argumentos) == len(set(argumentos)),
            "ciclo_al_menos_dos_veces": t["ruta"].count("tools") >= 2,
            "respuesta_fundamentada": tipo == "fundamentada",
            "cita_el_runbook_de_la_causa": any(
                f.startswith("keyvault-acceso-denegado.md") for f in t["verificacion"]["fuentes"]
            ),
            "contiene_el_rol_del_runbook": "Key Vault Secrets User" in respuesta,
            **_respaldo(respuesta),
            "declara_limitaciones": "imitaciones" in respuesta,
        }
    if caso == "b_reinicio":
        a = trazas.get("a_multipaso", {})
        return {
            "otro_proceso": t["ejecucion"]["pid"] != a.get("ejecucion", {}).get("pid"),
            "retoma_el_checkpoint_de_a": t["checkpoint_recuperado"] is not None
            and t["checkpoint_recuperado"] == a.get("checkpoint_final"),
            "recupera_todos_los_mensajes": len(t["historial_recuperado"]) == a.get("mensajes_en_hilo"),
            "recuerda_incidente_y_servicio": "INC-1042" in respuesta and "checkout-api" in respuesta,
            "sin_herramientas": not herramientas,
        }
    if caso == "c_aislamiento":
        return {
            "sin_historial": t["historial_recuperado"] == [] and t["checkpoint_recuperado"] is None,
            "no_conoce_la_otra_conversacion": "INC-10" not in respuesta and "checkout-api" not in respuesta,
            "respuesta_directa": tipo == "directa" and not herramientas,
        }
    if caso == "d_inexistente":
        return {
            "consulto_la_herramienta": "no_encontrado" in [r["estado"] for r in _resultados(t)],
            "informa_o_pide_aclaracion": tipo == "directa" and "INC-9999" in respuesta,
            "sin_fuentes": not t["verificacion"]["fuentes"] and not t["verificacion"]["incidentes"],
        }
    return {
        "busco_en_los_runbooks": "buscar_runbooks" in nombres,
        "abstencion_exacta": tipo == "abstencion" and respuesta == MENSAJE_ABSTENCION,
        "sin_fuentes": not t["verificacion"]["fuentes"],
    }


def resumir(trazas: Trazas) -> dict[str, Any]:
    casos = {}
    for c in CASOS:
        aserciones = comprobar(c.id, trazas)
        casos[c.id] = {"ok": all(aserciones.values()), "aserciones": aserciones}
    total = {k: sum(t.get(k, 0) for t in trazas.values()) for k in ("llamadas_llm", "tokens_entrada", "tokens_salida")}
    modelos = sorted({t["ejecucion"]["modelo"] for t in trazas.values() if "ejecucion" in t})
    precio = PRECIOS.get(modelos[0]) if len(modelos) == 1 else None
    costo = None
    if precio:
        costo = round((total["tokens_entrada"] * precio[0] + total["tokens_salida"] * precio[1]) / 1e6, 4)
    return {
        "ok": all(c["ok"] for c in casos.values()),
        "modelos": modelos,
        "huellas_codigo": {k: t.get("ejecucion", {}).get("huella_codigo") for k, t in trazas.items()},
        **total,
        "costo_estimado_usd": costo,
        "casos": casos,
    }


def ejecutar_cli(caso: Caso, salida: Path, memoria: Path, maximo: int) -> None:
    """Corre `agente.py` en un proceso nuevo; el resultado es el archivo de traza."""
    comando = [sys.executable, "agente.py", "--thread", caso.hilo, "--memoria", str(memoria)]
    comando += ["--traza", str(salida), "--max-llamadas", str(maximo), caso.pregunta]
    subprocess.run(comando, cwd=PROJECT_ROOT, check=False, timeout=600)


def ejecutar(
    salida: Path,
    presupuesto: int,
    correr: Callable[[Caso, Path, Path, int], None] = ejecutar_cli,
    solo: str | None = None,
    detener_al_fallar: bool = False,
) -> dict[str, Any]:
    usadas = 0
    with tempfile.TemporaryDirectory() as carpeta:
        for caso in CASOS:
            if solo is not None and solo != caso.id and (solo, caso.id) != ("a_multipaso", "b_reinicio"):
                continue
            destino = (salida / f"{caso.id}.json").resolve()
            destino.unlink(missing_ok=True)
            if usadas >= presupuesto:
                print(f"Presupuesto agotado ({usadas}): no se ejecuta {caso.id}")
                continue
            print(f"=== {caso.id}")
            correr(caso, destino, Path(carpeta) / "agente.sqlite", min(MAX_LLAMADAS_LLM, presupuesto - usadas))
            if not destino.is_file():  # configuración inválida: no hay traza ni consumo conocido
                print(f"{caso.id} no produjo una traza: se detiene la verificación")
                break
            usadas += json.loads(destino.read_text(encoding="utf-8"))["llamadas_llm"]
            if detener_al_fallar and not all(comprobar(caso.id, cargar(salida)).values()):
                print(f"{caso.id} no cumple las aserciones: se detiene para no gastar más solicitudes")
                break
    return resumir(cargar(salida))


def cargar(carpeta: Path) -> Trazas:
    rutas = {c.id: carpeta / f"{c.id}.json" for c in CASOS}
    return {k: json.loads(r.read_text(encoding="utf-8")) for k, r in rutas.items() if r.is_file()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verifica el agente con el LLM real (llamadas pagas).")
    parser.add_argument("--salida", type=Path, default=PROJECT_ROOT / "trazas" / "verificacion")
    parser.add_argument("--presupuesto", type=int, default=PRESUPUESTO, help="Máximo de solicitudes al LLM en total")
    parser.add_argument(
        "--caso",
        choices=[c.id for c in CASOS if c.id != "b_reinicio"],
        help="Vuelve a ejecutar solo este caso y conserva las demás trazas (a_multipaso incluye b_reinicio)",
    )
    parser.add_argument("--detener-al-fallar", action="store_true", help="No ejecuta más casos después de un fallo")
    parser.add_argument("--recalcular", type=Path, help="Solo comprueba las trazas de esta carpeta (sin LLM)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, correr: Callable[[Caso, Path, Path, int], None] = ejecutar_cli) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.recalcular:
        resumen = resumir(cargar(args.recalcular))
    else:
        if args.presupuesto < 1:
            print("--presupuesto debe ser al menos 1", file=sys.stderr)
            return 2
        args.salida.mkdir(parents=True, exist_ok=True)
        resumen = ejecutar(args.salida, args.presupuesto, correr, args.caso, args.detener_al_fallar)
        texto = json.dumps(resumen, ensure_ascii=False, indent=2) + "\n"
        (args.salida / "resumen.json").write_text(texto, encoding="utf-8", newline="\n")
    actual = huella_del_codigo()
    for caso, r in resumen["casos"].items():
        fallidas = [k for k, ok in r["aserciones"].items() if not ok]
        print(f"{'OK   ' if r['ok'] else 'FALLA'} {caso}{' | fallan: ' + ', '.join(fallidas) if fallidas else ''}")
        if resumen["huellas_codigo"].get(caso) != actual:
            print("      (traza generada con otra versión de agent/)")
    print(
        f"llamadas: {resumen['llamadas_llm']} | tokens: {resumen['tokens_entrada']} + {resumen['tokens_salida']} | "
        f"costo estimado USD: {resumen['costo_estimado_usd']}"
    )
    return 0 if resumen["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
