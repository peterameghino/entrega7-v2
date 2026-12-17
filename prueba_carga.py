"""Prueba de carga del Módulo 7: N solicitudes concurrentes contra la API real y seguimiento hasta el final.

Uso (con la API, el worker, Redis y Phoenix en marcha; cada tarea hace llamadas pagas al LLM):
    python prueba_carga.py --url http://127.0.0.1:8000 --n 5 --salida resultados/m7/carga.json

Envía las N solicitudes a la vez (una barrera de hilos), mide la latencia de aceptación HTTP de cada una, consulta el
estado de todas hasta que terminan y, mientras tanto, mide la latencia de GET /health (la API debe seguir respondiendo
mientras los agentes trabajan). El resumen separa: aceptación HTTP (cliente), espera en cola, ejecución del grafo y
total. Los percentiles se calculan acá solo como control cruzado del panel de Phoenix (interpolación lineal entre
rangos, como `numpy.percentile`); con 5 muestras no son una medición estadística de capacidad.

Solo usa la biblioteca estándar. Códigos de salida: 0 todas las tareas terminaron, 1 alguna no terminó o falló el envío.
"""

import argparse
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PREGUNTAS = [
    "Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos a seguir, con referencias.",
    "Investigá el incidente INC-1038 y explicá por qué config-sync no puede leer sus secretos, con referencias.",
    "Investigá el incidente INC-1051 hasta la causa raíz y proponé los pasos a seguir, con referencias.",
    "Investigá el incidente INC-1060 y proponé los pasos a seguir según los runbooks, con referencias.",
    "Investigá el incidente INC-1063 y decí si la evidencia alcanza para un diagnóstico, con referencias.",
]
FINALES = {"DONE", "FAILED", "REJECTED", "WAITING_APPROVAL"}


def percentil(valores: list[float], p: float) -> float | None:
    """Percentil con interpolación lineal entre rangos (método por defecto de numpy)."""
    if not valores:
        return None
    orden = sorted(valores)
    posicion = (len(orden) - 1) * p / 100
    bajo, alto = math.floor(posicion), math.ceil(posicion)
    return round(orden[bajo] + (orden[alto] - orden[bajo]) * (posicion - bajo), 1)


def _pedir(metodo: str, url: str, cuerpo: dict[str, Any] | None = None, timeout: float = 30) -> tuple[int, Any, dict]:
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    solicitud = urllib.request.Request(url, data=datos, method=metodo, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(solicitud, timeout=timeout) as respuesta:
            return respuesta.status, json.loads(respuesta.read() or b"null"), dict(respuesta.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"null"), dict(exc.headers)


def enviar_concurrentes(url: str, preguntas: list[str]) -> list[dict[str, Any]]:
    barrera = threading.Barrier(len(preguntas))
    envios: list[dict[str, Any]] = [{} for _ in preguntas]

    def enviar(i: int, pregunta: str) -> None:
        barrera.wait()
        enviado = datetime.now(UTC).isoformat(timespec="milliseconds")
        inicio = time.perf_counter()
        try:
            estado, cuerpo, cabeceras = _pedir("POST", f"{url}/tasks", {"pregunta": pregunta})
        except OSError as exc:
            envios[i] = {"indice": i, "error": type(exc).__name__}
            return
        envios[i] = {
            "indice": i,
            "pregunta": pregunta,
            "enviado_utc": enviado,
            "http_status": estado,
            "aceptacion_http_ms": round((time.perf_counter() - inicio) * 1000, 1),
            "server_timing": cabeceras.get("server-timing") or cabeceras.get("Server-Timing"),
            "job_id": (cuerpo or {}).get("job_id"),
        }

    hilos = [threading.Thread(target=enviar, args=(i, p)) for i, p in enumerate(preguntas)]
    for hilo in hilos:
        hilo.start()
    for hilo in hilos:
        hilo.join()
    return envios


def esperar(url: str, job_ids: list[str], limite_s: float, intervalo_s: float) -> tuple[dict[str, Any], list[float]]:
    estados: dict[str, Any] = {}
    latencias_salud: list[float] = []
    fin = time.monotonic() + limite_s
    while time.monotonic() < fin:
        inicio = time.perf_counter()
        _pedir("GET", f"{url}/health")
        latencias_salud.append(round((time.perf_counter() - inicio) * 1000, 1))
        for job_id in job_ids:
            _, cuerpo, _ = _pedir("GET", f"{url}/tasks/{job_id}")
            estados[job_id] = cuerpo
        if all((estados[j] or {}).get("estado") in FINALES for j in job_ids):
            break
        time.sleep(intervalo_s)
    return estados, latencias_salud


def solapamiento_maximo(intervalos: list[tuple[str, str]]) -> int:
    eventos = sorted([(a, 1) for a, _ in intervalos] + [(b, -1) for _, b in intervalos], key=lambda e: (e[0], e[1]))
    actual = maximo = 0
    for _, delta in eventos:
        actual += delta
        maximo = max(maximo, actual)
    return maximo


def resumir(envios: list[dict[str, Any]], estados: dict[str, Any], salud: list[float]) -> dict[str, Any]:
    tareas = []
    intervalos = []
    for envio in envios:
        t = estados.get(envio.get("job_id") or "", {}) or {}
        m = t.get("metricas") or {}
        segmentos = m.get("segmentos") or []
        intervalos += [(s["inicio"], s["fin"]) for s in segmentos if s.get("fin")]
        tareas.append(
            {
                "job_id": envio.get("job_id"),
                "pregunta": envio.get("pregunta"),
                "http_status": envio.get("http_status"),
                "estado": t.get("estado"),
                "trace_ids": [s.get("trace_id") for s in segmentos],
                "worker": [s.get("worker") for s in segmentos],
                "diagnostico": ((t.get("resultado") or {}).get("diagnostico") or {}).get("tipo"),
                "error": t.get("error"),
                "aceptacion_http_ms": envio.get("aceptacion_http_ms"),
                "server_timing": envio.get("server_timing"),
                "espera_en_cola_ms": m.get("espera_en_cola_ms"),
                "ejecucion_ms": m.get("ejecucion_ms"),
                "total_ms": m.get("total_ms"),
                "llamadas_llm": m.get("llamadas_llm"),
                "errores_llm": sum(s.get("errores_llm", 0) for s in segmentos),
                "tokens_entrada": m.get("tokens_entrada"),
                "tokens_salida": m.get("tokens_salida"),
                "costo_estimado_usd": m.get("costo_estimado_usd"),
            }
        )
    ejecuciones = [t["ejecucion_ms"] for t in tareas if t["ejecucion_ms"] is not None]
    aceptaciones = [t["aceptacion_http_ms"] for t in tareas if t["aceptacion_http_ms"] is not None]
    costos = [t["costo_estimado_usd"] for t in tareas if t["costo_estimado_usd"] is not None]
    return {
        "tareas": tareas,
        "agregado": {
            "n": len(tareas),
            "job_ids_distintos": len({t["job_id"] for t in tareas if t["job_id"]}),
            "terminadas": sum(t["estado"] in FINALES for t in tareas),
            "por_estado": dict(Counter(str(t["estado"]) for t in tareas)),
            "solapamiento_maximo_de_ejecuciones": solapamiento_maximo(intervalos),
            "aceptacion_http_ms": {"max": max(aceptaciones, default=None), "p95": percentil(aceptaciones, 95)},
            "ejecucion_ms": {
                "min": min(ejecuciones, default=None),
                "p50": percentil(ejecuciones, 50),
                "p95": percentil(ejecuciones, 95),
                "max": max(ejecuciones, default=None),
            },
            "health_durante_la_carga_ms": {
                "consultas": len(salud),
                "p95": percentil(salud, 95),
                "max": max(salud, default=None),
            },
            "llamadas_llm": sum(t["llamadas_llm"] or 0 for t in tareas),
            "errores_llm": sum(t["errores_llm"] for t in tareas),
            "tokens_entrada": sum(t["tokens_entrada"] or 0 for t in tareas),
            "tokens_salida": sum(t["tokens_salida"] or 0 for t in tareas),
            "costo_estimado_usd_total": round(sum(costos), 6) if len(costos) == len(tareas) else None,
            "nota": "costos estimados con la tabla de precios del worker; percentiles calculados como control cruzado",
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="N solicitudes concurrentes contra la API del DevOps Agent.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=5, help="Solicitudes concurrentes (1 a 5; por defecto 5)")
    parser.add_argument("--limite-s", type=float, default=900, help="Espera máxima hasta que todas terminen")
    parser.add_argument("--intervalo-s", type=float, default=2.0, help="Período de consulta del estado")
    parser.add_argument("--salida", type=Path, help="Guarda el resumen en este archivo JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if not 1 <= args.n <= len(PREGUNTAS):
        print(f"--n debe estar entre 1 y {len(PREGUNTAS)}", file=sys.stderr)
        return 2
    url = args.url.rstrip("/")
    inicio = datetime.now(UTC).isoformat(timespec="seconds")
    envios = enviar_concurrentes(url, PREGUNTAS[: args.n])
    job_ids = [e["job_id"] for e in envios if e.get("http_status") == 202 and e.get("job_id")]
    estados, salud = esperar(url, job_ids, args.limite_s, args.intervalo_s)
    resumen = {"inicio_utc": inicio, "fin_utc": datetime.now(UTC).isoformat(timespec="seconds"), "url": url}
    resumen |= resumir(envios, estados, salud)
    texto = json.dumps(resumen, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        args.salida.write_text(texto + "\n", encoding="utf-8", newline="\n")
    agregado = resumen["agregado"]
    for t in resumen["tareas"]:
        print(
            f"{t['job_id']} {t['estado']:<16} aceptación {t['aceptacion_http_ms']} ms | cola {t['espera_en_cola_ms']} "
            f"ms | ejecución {t['ejecucion_ms']} ms | {t['llamadas_llm']} llamadas | trazas {t['trace_ids']}"
        )
    print(json.dumps(agregado, ensure_ascii=False, indent=2))
    ok = len(job_ids) == args.n and agregado["terminadas"] == args.n
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
