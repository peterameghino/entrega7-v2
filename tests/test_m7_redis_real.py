"""Persistencia real (Módulo 7): estado, cola y checkpoints de LangGraph en un servidor Redis, a través de procesos.

OPCIONAL: se omite salvo que `M7_REDIS_URL` apunte a un Redis 8+ (con JSON y Query Engine) de pruebas, por ejemplo
`docker compose up -d redis` y `M7_REDIS_URL=redis://127.0.0.1:6379/0`. Cada paso corre en un proceso nuevo
(`tests/m7_proceso.py`): la pausa, la decisión y la reanudación no comparten memoria, solo Redis. Modelo SIMULADO.
"""

import json
import os
import subprocess
import sys
from uuid import uuid4

import pytest

URL = os.environ.get("M7_REDIS_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="definir M7_REDIS_URL para usar un Redis real de pruebas")


def paso(prefijo: str, *args: str):
    salida = subprocess.run(
        [sys.executable, "-m", "tests.m7_proceso", URL, prefijo, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return json.loads(salida.stdout.strip().splitlines()[-1])


@pytest.fixture
def prefijo() -> str:
    return f"prueba-{uuid4().hex[:8]}"


def test_pause_survives_process_restart_and_approval_resumes_the_same_thread(prefijo):
    job_id = paso(prefijo, "crear", "rollback_despliegue")
    pausado = paso(prefijo, "procesar")
    pid_pausa = pausado["metricas"]["segmentos"][0]["worker"]
    assert pausado["job_id"] == job_id and pausado["estado"] == "WAITING_APPROVAL"
    checkpoint = paso(prefijo, "checkpoint", job_id)  # otro proceso lee el checkpoint pausado desde Redis
    assert checkpoint["next"] == ["aprobacion"] and checkpoint["interrupts"] == 1 and checkpoint["efecto"] is None
    assert paso(prefijo, "decidir", job_id, "si") == "PENDING"
    final = paso(prefijo, "procesar")  # un worker distinto, en un proceso distinto
    assert final["job_id"] == job_id and final["estado"] == "DONE"
    assert final["metricas"]["segmentos"][1]["worker"] != pid_pausa
    assert final["metricas"]["segmentos"][1]["llamadas_llm"] == 0  # continúa: no repite el diagnóstico
    despues = paso(prefijo, "checkpoint", job_id)
    assert despues["next"] == [] and despues["accion"] == "ejecutada"
    assert despues["checkpoint_id"] != checkpoint["checkpoint_id"]
    assert despues["efecto"]["aprobado_por"] == "oncall-1" and despues["efecto"]["simulada"] is True


def test_rejection_after_restart_never_executes_the_action(prefijo):
    job_id = paso(prefijo, "crear", "reiniciar_despliegue")
    assert paso(prefijo, "procesar")["estado"] == "WAITING_APPROVAL"
    assert paso(prefijo, "decidir", job_id, "no") == "PENDING"
    final = paso(prefijo, "procesar")
    assert final["estado"] == "REJECTED"
    assert paso(prefijo, "checkpoint", job_id) | {"checkpoint_id": None} == {
        "next": [],
        "interrupts": 0,
        "checkpoint_id": None,
        "accion": "rechazada",
        "efecto": None,
    }


def test_read_only_task_and_isolated_checkpoints(prefijo):
    primero = paso(prefijo, "crear")
    segundo = paso(prefijo, "crear")
    resultados = {r["job_id"]: r for r in (paso(prefijo, "procesar"), paso(prefijo, "procesar"))}
    assert set(resultados) == {primero, segundo}
    for r in resultados.values():
        assert r["estado"] == "DONE" and r["resultado"]["accion"]["estado"] == "no_solicitada"
    a, b = paso(prefijo, "checkpoint", primero), paso(prefijo, "checkpoint", segundo)
    assert a["checkpoint_id"] != b["checkpoint_id"] and a["next"] == b["next"] == []
