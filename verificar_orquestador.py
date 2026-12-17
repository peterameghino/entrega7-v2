"""Verificación repetible del orquestador con el LLM real: cada caso corre `orquestador.py` en un proceso nuevo.

Uso (hace llamadas pagas al LLM del .env; nunca en CI; antes: python ingestar.py):
    python verificar_orquestador.py                                       # trazas en trazas/orquestador/
    python verificar_orquestador.py --salida resultados/orquestador       # la evidencia publicada
    python verificar_orquestador.py --recalcular resultados/orquestador   # sin LLM: vuelve a comprobar las trazas

Casos, en este orden (A y B comparten thread_id; C usa otro thread_id del mismo archivo SQLite):
- c_sin_evidencia: un incidente que los runbooks no cubren. Debe terminar con el cierre de dominio por evidencia
  insuficiente, sin agotar topes ni fallar. Va primero, con su propio tope completo: es el caso de terminación más
  exigente.
- a_delegacion: un pedido que necesita a los dos especialistas y termina con una respuesta validada y respaldada.
- b_reinicio: otro proceso lee el hilo de A desde SQLite (`--historial`, sin LLM).

Cada caso con LLM recibe su propio tope completo de solicitudes (`MAX_LLAMADAS_LLM`): un caso no le quita margen a
otro. `--presupuesto` es el máximo total; un caso que ya no entra completo no se ejecuta (no se le da un tope menor).
Además de las aserciones de cada caso, la corrida exige al menos un refinamiento real: que el supervisor vuelva a
delegar en un mismo especialista dentro de una consulta.
Códigos de salida: 0 todas las aserciones pasan, 1 alguna falla, 2 error de configuración o de uso.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.respaldo import ID_FRAGMENTO, problemas_de_comandos, problemas_de_estructura
from agent.tools import cargar_incidentes
from agents.runtime import huella_del_codigo
from agents.supervisor import MAX_DELEGACIONES
from agents.synthesis import MENSAJE_SIN_DIAGNOSTICO
from agents.validation import afirmaciones_no_observadas
from orquestador import MAX_LLAMADAS_LLM
from rag.documents import DATA_DIR, PROJECT_ROOT

PRESUPUESTO = 2 * MAX_LLAMADAS_LLM  # los dos casos con LLM, cada uno con su tope completo
# USD por millón de tokens (entrada, salida). Página oficial de precios de Anthropic consultada el 2026-12-02.
PRECIOS = {"claude-haiku-4-5": (1.0, 5.0)}
ESPECIALISTAS = ("investigador", "analista")
CIERRE_SOLO_ADMISIBLE = "solo cierre es admisible"


@dataclass(frozen=True)
class Caso:
    id: str
    hilo: str
    pregunta: str | None  # None: solo lee el historial (sin LLM)


CASOS = (
    Caso(
        "c_sin_evidencia",
        "verif6-2",
        "Investigá el incidente INC-1060 hasta la causa y proponé los pasos a seguir, con referencias de runbooks.",
    ),
    Caso(
        "a_delegacion",
        "verif6-1",
        "Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos a seguir, con referencias.",
    ),
    Caso("b_reinicio", "verif6-1", None),
)

Trazas = dict[str, dict[str, Any]]


def _llamadas(traza: dict[str, Any], clave: str) -> list[dict[str, Any]]:
    return [c for p in traza["pasos"] for c in p.get(clave, {}).get("llamadas", [])]


def _respaldo(respuesta: str) -> dict[str, bool]:
    """Recalcula el respaldo de la respuesta desde los archivos fuente (runbooks e incidentes), sin LLM."""
    incidentes = cargar_incidentes()
    citados = {i.split("#")[0] for i in ID_FRAGMENTO.findall(respuesta)}
    runbooks = [(DATA_DIR / d).read_text(encoding="utf-8") for d in sorted(citados) if (DATA_DIR / d).is_file()]
    consultados = [i for k, i in incidentes.items() if k in respuesta]
    hechos = [t for i in consultados for t in [*i.sintomas, *i.evidencia, *i.cambios_recientes]]
    fuentes = runbooks + hechos
    informe = respuesta[respuesta.find("## Hechos") :] if "## Hechos" in respuesta else respuesta
    # Sin sección de hipótesis (p. ej. una respuesta de cierre) la aserción es falsa, no una excepción.
    seccion = informe.split("## Hipótesis")[1].split("## Pasos")[0] if "## Hipótesis" in informe else ""
    lineas_hipotesis = seccion.strip().splitlines()
    fuera_de_citas = re.sub(r"«[^«»]*»", " ", respuesta)
    return {
        "estructura_y_hechos_literales": not problemas_de_estructura(informe, incidentes),
        "comandos_en_las_fuentes": not problemas_de_comandos(respuesta, fuentes, " ".join(fuentes).casefold()),
        "hipotesis_rotuladas_como_no_confirmadas": bool(lineas_hipotesis)
        and all(x.startswith("- Hipótesis no confirmada") for x in lineas_hipotesis if x.strip()),
        "sin_cambios_ni_transiciones_no_observados": not afirmaciones_no_observadas(fuera_de_citas, " ".join(fuentes)),
    }


def _aportes_atribuidos(traza: dict[str, Any]) -> bool:
    """Cada aporte del paso lo firmó el nodo que lo produjo, y los aportes de la traza son de esta consulta."""
    propios = all(a["agente"] == p["nodo"] for p in traza["pasos"] for a in p["aportes"])
    return propios and all(c["consulta_id"] == traza["consulta_id"] for c in traza["contribuciones"])


def _decide_el_modelo(decisiones: list[dict[str, Any]]) -> bool:
    """Cada decisión la propuso el modelo, salvo el cierre forzado cuando era el único destino admisible."""
    del_modelo = [d for d in decisiones if d["propuesta"] is not None]
    forzadas = [d for d in decisiones if d["propuesta"] is None]
    return len(del_modelo) >= 2 and all(d["regla"] == CIERRE_SOLO_ADMISIBLE for d in forzadas)


def comprobar(caso: str, trazas: Trazas) -> dict[str, bool]:
    """Aserciones de un caso sobre las trazas guardadas. Todas deben ser verdaderas."""
    t = trazas.get(caso)
    if t is None or "error" in t:
        return {"sin_error": False}
    if caso == "b_reinicio":
        a = trazas.get("a_delegacion", {})
        return {
            "otro_proceso": t["ejecucion"]["pid"] != a.get("ejecucion", {}).get("pid"),
            "mismo_checkpoint_que_a": t["checkpoint"] is not None and t["checkpoint"] == a.get("checkpoint_final"),
            "recupera_pregunta_y_respuesta": [m["texto"] for m in t["mensajes"]]
            == [a.get("consulta"), a.get("respuesta")],
            "recupera_los_aportes": [c for c in t["contribuciones"] if c["consulta_id"] == "c1"]
            == a.get("contribuciones"),
            "sin_consulta_pendiente": t["pendiente"] == [],
            "sin_llamadas_al_llm": t.get("llamadas_llm", 0) == 0,
        }
    decisiones, resultado, ruta = t["decisiones"], t["resultado"], t["ruta"]
    aportes_ok = Counter(c["agente"] for c in t["contribuciones"] if c["estado"] == "ok")
    investigacion = _llamadas(t, "investigacion")
    comunes = {
        "supervisor_decide_con_el_modelo": _decide_el_modelo(decisiones),
        "aportes_atribuidos": _aportes_atribuidos(t),
        "investigador_uso_herramientas": any(c["estado"] in ("ok", "incompleto") for c in investigacion),
        "terminacion_acotada_sin_agotar_topes": len(decisiones) <= MAX_DELEGACIONES + 1
        and t["llamadas_llm"] < MAX_LLAMADAS_LLM
        and "presupuesto_agotado" not in t
        and resultado.get("causa") not in ("presupuesto", "pasos", "tope", "error", "decision_invalida"),
        "sin_consulta_pendiente": t.get("pendiente") == [],
    }
    if caso == "a_delegacion":
        pasos_validador = [p for p in t["pasos"] if p["nodo"] == "validador"]
        aprobado = next((p["validacion"] for p in pasos_validador if p["validacion"]["aprobado"]), None)
        analisis = [c for c in _llamadas(t, "diagnostico") if c["herramienta"] != "entregar_diagnostico"]
        return {
            **comunes,
            "hilo_aislado": t["mensajes_recuperados"] == 0 and t["aportes_recuperados"] == 0,
            "ambos_especialistas_aportan": all(aportes_ok[e] >= 1 for e in ESPECIALISTAS),
            "busca_runbooks": any(c["herramienta"] == "buscar_runbooks" and c["estado"] == "ok" for c in investigacion),
            "analista_usa_sus_herramientas": any(c["estado"] == "ok" for c in analisis),
            "validado_antes_de_sintetizar": aprobado is not None
            and ruta.index("validador") < ruta.index("sintetizador")
            and aprobado["diagnostico_version"] == resultado.get("diagnostico_version"),
            "respuesta_validada": resultado["tipo"] == "validada"
            and resultado["causa"] == "diagnostico_aprobado"
            and ruta[-1] == "sintetizador",
            "cita_el_runbook_de_la_causa": any(
                f.startswith("keyvault-acceso-denegado.md") for f in resultado["fuentes"]
            ),
            "contiene_el_rol_del_runbook": "Key Vault Secrets User" in t["respuesta"],
            **_respaldo(t["respuesta"]),
        }
    diagnosticos = [p["diagnostico"] for p in t["pasos"] if "diagnostico" in p]
    return {
        **comunes,
        "busco_en_los_runbooks": any(c["herramienta"] == "buscar_runbooks" for c in investigacion),
        "cierre_de_dominio_por_evidencia_insuficiente": resultado["tipo"] == "evidencia_insuficiente"
        and resultado["causa"] in ("evidencia_insuficiente_declarada", "sin_evidencia"),
        "el_analista_reconoce_la_insuficiencia": resultado["causa"] == "sin_evidencia"
        or any(d["evidencia_suficiente"] is False for d in diagnosticos),
        "sin_sintesis": "sintetizador" not in ruta,
        "respuesta_de_cierre": t["respuesta"].startswith(MENSAJE_SIN_DIAGNOSTICO)
        and "## Pasos" not in t["respuesta"]
        and "## Hipótesis" not in t["respuesta"],
    }


def refinamiento(traza: dict[str, Any]) -> list[str]:
    """Especialistas delegados más de una vez en la consulta (refinamiento pedido por el supervisor)."""
    usos = Counter(d["destino"] for d in traza.get("decisiones", []))
    return [e for e in ESPECIALISTAS if usos[e] >= 2]


def resumir(trazas: Trazas) -> dict[str, Any]:
    casos = {}
    for c in CASOS:
        aserciones = comprobar(c.id, trazas)
        casos[c.id] = {"ok": all(aserciones.values()), "aserciones": aserciones}
    claves = ("llamadas_llm", "tokens_entrada", "tokens_salida")
    total = {k: sum(t.get(k, 0) for t in trazas.values()) for k in claves}
    modelos = sorted(
        {t["ejecucion"]["modelo"] for t in trazas.values() if t.get("ejecucion", {}).get("modelo")} - {"simulado"}
    )
    precio = PRECIOS.get(modelos[0]) if len(modelos) == 1 else None
    costo = (
        round((total["tokens_entrada"] * precio[0] + total["tokens_salida"] * precio[1]) / 1e6, 4) if precio else None
    )
    refinado = {k: refinamiento(t) for k, t in trazas.items() if "decisiones" in t}
    corrida = {"refinamiento_real_observado": any(refinado.values())}
    return {
        "ok": all(c["ok"] for c in casos.values()) and all(corrida.values()),
        "modelos": modelos,
        "huellas_codigo": {k: t.get("ejecucion", {}).get("huella_codigo") for k, t in trazas.items()},
        **total,
        "llamadas_por_caso": {k: t.get("llamadas_llm", 0) for k, t in trazas.items()},
        "costo_estimado_usd": costo,
        "refinamiento_observado": refinado,
        "aserciones_de_la_corrida": corrida,
        "casos": casos,
    }


def ejecutar_cli(caso: Caso, salida: Path, memoria: Path, maximo: int) -> None:
    """Corre `orquestador.py` en un proceso nuevo; el resultado es el archivo de traza."""
    comando = [
        sys.executable,
        "orquestador.py",
        "--thread",
        caso.hilo,
        "--memoria",
        str(memoria),
        "--traza",
        str(salida),
    ]
    comando += ["--historial"] if caso.pregunta is None else ["--max-llamadas", str(maximo), caso.pregunta]
    # Sin reintentos del SDK y con margen de salida para el diagnóstico estructurado; sin trazas externas.
    entorno = {**os.environ, "LLM_MAX_RETRIES": "0", "LLM_MAX_TOKENS": "2048", "LANGSMITH_TRACING": "false"}
    subprocess.run(comando, cwd=PROJECT_ROOT, check=False, timeout=900, env=entorno)


def ejecutar(
    salida: Path,
    presupuesto: int,
    correr: Callable[[Caso, Path, Path, int], None] = ejecutar_cli,
    detener_al_fallar: bool = True,
) -> dict[str, Any]:
    usadas = 0
    with tempfile.TemporaryDirectory() as carpeta:
        for caso in CASOS:
            destino = (salida / f"{caso.id}.json").resolve()
            destino.unlink(missing_ok=True)
            if caso.pregunta is not None and presupuesto - usadas < MAX_LLAMADAS_LLM:
                print(f"No queda un tope completo para {caso.id} ({presupuesto - usadas} < {MAX_LLAMADAS_LLM})")
                continue
            print(f"=== {caso.id}")
            correr(caso, destino, Path(carpeta) / "orquestador.sqlite", MAX_LLAMADAS_LLM)
            if not destino.is_file():  # configuración inválida: no hay traza ni consumo conocido
                print(f"{caso.id} no produjo una traza: se detiene la verificación")
                break
            usadas += json.loads(destino.read_text(encoding="utf-8")).get("llamadas_llm", 0)
            if detener_al_fallar and not all(comprobar(caso.id, cargar(salida)).values()):
                print(f"{caso.id} no cumple las aserciones: se detiene para no gastar más solicitudes")
                break
    return resumir(cargar(salida))


def cargar(carpeta: Path) -> Trazas:
    rutas = {c.id: carpeta / f"{c.id}.json" for c in CASOS}
    return {k: json.loads(r.read_text(encoding="utf-8")) for k, r in rutas.items() if r.is_file()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verifica el orquestador con el LLM real (llamadas pagas).")
    parser.add_argument("--salida", type=Path, default=PROJECT_ROOT / "trazas" / "orquestador")
    parser.add_argument("--presupuesto", type=int, default=PRESUPUESTO, help="Máximo de solicitudes al LLM en total")
    parser.add_argument("--seguir-al-fallar", action="store_true", help="Ejecuta los casos restantes tras un fallo")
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
        resumen = ejecutar(args.salida, args.presupuesto, correr, not args.seguir_al_fallar)
        texto = json.dumps(resumen, ensure_ascii=False, indent=2) + "\n"
        (args.salida / "resumen.json").write_text(texto, encoding="utf-8", newline="\n")
    actual = huella_del_codigo()
    for caso, r in resumen["casos"].items():
        fallidas = [k for k, ok in r["aserciones"].items() if not ok]
        print(f"{'OK   ' if r['ok'] else 'FALLA'} {caso}{' | fallan: ' + ', '.join(fallidas) if fallidas else ''}")
        if resumen["huellas_codigo"].get(caso) not in (None, actual):
            print("      (traza generada con otra versión del código del orquestador)")
    for nombre, ok in resumen["aserciones_de_la_corrida"].items():
        print(f"{'OK   ' if ok else 'FALLA'} corrida: {nombre}")
    print(
        f"llamadas: {resumen['llamadas_llm']} | tokens: {resumen['tokens_entrada']} + {resumen['tokens_salida']} | "
        f"costo estimado USD: {resumen['costo_estimado_usd']} | refinamiento: {resumen['refinamiento_observado']}"
    )
    return 0 if resumen["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
