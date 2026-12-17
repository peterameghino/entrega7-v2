"""API REST del Módulo 7 (FastAPI): contratos, aceptación asíncrona, errores explícitos y aprobación.

Redis SIMULADO (`fakeredis`) inyectado en la aplicación; sin worker, salvo donde se indica (las tareas quedan en la
cola, que es justamente lo que la API debe hacer sin esperar a los agentes).
"""

import json
import re

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient

from app.main import crear_app
from app.schemas import JOB_ID_RE
from app.store import Almacen
from tests.m7_fakes import PREGUNTA, Entorno


@pytest.fixture
def entorno() -> Entorno:
    return Entorno()


@pytest.fixture
def cliente(entorno: Entorno):
    with TestClient(crear_app(entorno.almacen)) as c:
        yield c


def test_post_tasks_returns_202_with_a_job_id_and_enqueues_without_running(cliente, entorno):
    r = cliente.post("/tasks", json={"pregunta": PREGUNTA})
    assert r.status_code == 202
    cuerpo = r.json()
    assert set(cuerpo) == {"job_id", "estado", "creado_en", "estado_url"}
    assert cuerpo["estado"] == "PENDING" and r.headers["location"] == f"/tasks/{cuerpo['job_id']}"
    assert r.headers["server-timing"].startswith("persistir-y-encolar;dur=")
    assert re.fullmatch(JOB_ID_RE[1:-1], cuerpo["job_id"])
    estado = cliente.get(f"/tasks/{cuerpo['job_id']}").json()
    assert estado["estado"] == "PENDING" and estado["resultado"] is None
    assert estado["solicitud"] == {"pregunta": PREGUNTA, "accion": None, "incidente": None}


async def test_creation_persists_and_enqueues_atomically(entorno):
    trabajo = await entorno.crear()
    assert json.loads(await entorno.redis.lindex(entorno.almacen.cola, 0)) == {"job_id": trabajo.job_id}
    assert (await entorno.almacen.obtener(trabajo.job_id)).estado == "PENDING"


def test_five_concurrent_style_submissions_get_independent_ids(cliente, entorno):
    ids = [cliente.post("/tasks", json={"pregunta": f"{PREGUNTA} {i}"}).json()["job_id"] for i in range(5)]
    assert len(set(ids)) == 5
    assert cliente.get("/health").json()["en_cola"] == 5


@pytest.mark.parametrize(
    "cuerpo",
    [
        {},
        {"pregunta": ""},
        {"pregunta": "   "},
        {"pregunta": "x" * 1001},
        {"pregunta": PREGUNTA, "extra": 1},
        {"pregunta": PREGUNTA, "accion": "rollback_despliegue"},  # sin incidente
        {"pregunta": PREGUNTA, "accion": "borrar_cluster", "incidente": "INC-1042"},
        {"pregunta": PREGUNTA, "accion": "rollback_despliegue", "incidente": "1042"},
        {"pregunta": 123},
    ],
)
def test_invalid_requests_are_rejected_with_422_and_nothing_is_enqueued(cliente, cuerpo):
    assert cliente.post("/tasks", json=cuerpo).status_code == 422
    assert cliente.get("/health").json()["en_cola"] == 0


def test_unknown_incident_and_malformed_json_are_422(cliente):
    r = cliente.post("/tasks", json={"pregunta": PREGUNTA, "accion": "rollback_despliegue", "incidente": "INC-9999"})
    assert r.status_code == 422 and "INC-9999" in r.json()["detail"]
    r = cliente.post("/tasks", content=b"{no es json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_missing_and_malformed_job_ids(cliente):
    assert cliente.get(f"/tasks/{'a' * 32}").status_code == 404
    assert cliente.get("/tasks/no-es-un-id").status_code == 422
    assert cliente.post(f"/tasks/{'a' * 32}/approve", json={"aprobado": True, "operador": "x"}).status_code == 404
    assert cliente.post("/tasks/xyz/approve", json={"aprobado": True, "operador": "x"}).status_code == 422


async def _en_espera(entorno: Entorno) -> str:
    creado = await entorno.crear(accion="rollback_despliegue", incidente="INC-1042")
    final = await entorno.procesar_siguiente(entorno.worker())
    assert final is not None and final.estado == "WAITING_APPROVAL"
    return creado.job_id


def test_approval_flow_and_duplicate_or_conflicting_decisions(cliente, entorno):
    job_id = cliente.portal.call(_en_espera, entorno)
    estado = cliente.get(f"/tasks/{job_id}").json()
    assert estado["estado"] == "WAITING_APPROVAL" and estado["aprobacion"]["accion_propuesta"]["simulada"] is True
    for invalido in (
        {"aprobado": "true", "operador": "x"},
        {"aprobado": True},
        {"aprobado": True, "operador": "con espacios"},
        {"aprobado": True, "operador": "x", "otro": 1},
    ):
        assert cliente.post(f"/tasks/{job_id}/approve", json=invalido).status_code == 422
    assert cliente.get(f"/tasks/{job_id}").json()["estado"] == "WAITING_APPROVAL"
    r = cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True, "operador": "oncall-1", "comentario": "ok"})
    assert r.status_code == 202 and r.json()["estado"] == "PENDING"
    assert r.json()["decision"]["operador"] == "oncall-1"
    for repetida in ({"aprobado": True, "operador": "oncall-1"}, {"aprobado": False, "operador": "otro"}):
        r = cliente.post(f"/tasks/{job_id}/approve", json=repetida)
        assert r.status_code == 409 and r.json()["estado_actual"] == "PENDING"
    final = cliente.portal.call(entorno.procesar_siguiente, entorno.worker())
    assert final.estado == "DONE" and final.resultado["accion"]["estado"] == "ejecutada"
    r = cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": False, "operador": "tarde"})
    assert r.status_code == 409 and r.json()["estado_actual"] == "DONE"


def test_approving_a_task_that_never_asked_for_approval_is_409(cliente, entorno):
    job_id = cliente.post("/tasks", json={"pregunta": PREGUNTA}).json()["job_id"]
    r = cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True, "operador": "x"})
    assert r.status_code == 409 and r.json()["estado_actual"] == "PENDING"


def test_failed_task_exposes_a_safe_error_through_the_api(cliente):
    from errors import LLMAuthenticationError
    from tests.orquestador_fakes import equipo

    entorno = Entorno(politica=equipo(supervisor=lambda m: LLMAuthenticationError("clave inválida")))
    with TestClient(crear_app(entorno.almacen)) as c:
        job_id = c.post("/tasks", json={"pregunta": PREGUNTA}).json()["job_id"]
        c.portal.call(entorno.procesar_siguiente, entorno.worker())
        estado = c.get(f"/tasks/{job_id}").json()
    assert estado["estado"] == "FAILED" and estado["error"]["tipo"] == "LLMAuthenticationError"


def test_health_reports_redis_queue_and_workers(cliente, entorno):
    cliente.portal.call(entorno.almacen.latir, "w1", 30)
    assert cliente.get("/health").json() == {"estado": "ok", "redis": True, "en_cola": 0, "workers_activos": 1}


def test_redis_unavailable_is_503_not_a_hang():
    caido = Almacen(FakeAsyncRedis(connected=False), "prueba")
    with TestClient(crear_app(caido)) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/tasks", json={"pregunta": PREGUNTA}).status_code == 503
        assert c.get(f"/tasks/{'a' * 32}").status_code == 503


def test_openapi_documents_the_public_contract(cliente):
    esquema = cliente.get("/openapi.json").json()
    assert {"/tasks", "/tasks/{job_id}", "/tasks/{job_id}/approve", "/health"} <= set(esquema["paths"])
    assert {"SolicitudTarea", "TareaAceptada", "Trabajo", "DecisionAprobacion"} <= set(esquema["components"]["schemas"])
    assert cliente.get("/docs").status_code == 200
