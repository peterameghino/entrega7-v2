"""Supervisor y analista con ChatAnthropic y ChatOpenAI reales contra un servidor falso en 127.0.0.1. NO prueba las
APIs reales: comprueba el formato de la salida estructurada, de `tool_choice` y cuántas solicitudes se hacen.
"""

import json
from typing import Any

import pytest

from agent import abrir_checkpointer, build_tools, cargar_incidentes
from agents import analysis, supervisor
from agents.runtime import MENSAJE_FALLO, Orquestador, leer_hilo
from clients.langchain_client import build_chat_model
from errors import LLMAuthenticationError
from graph import RECURSION_LIMIT, build_graph
from state import ArtefactoInvestigacion, IncidenteAtribuido

from .conftest import FAKE_KEY, make_config
from .orquestador_fakes import RetrieverSimulado
from .test_extraction_http import ScriptedServer, openai_completion

INCIDENTES = cargar_incidentes()


def anthropic_tool(nombre: str, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    contenido = [{"type": "tool_use", "id": "c1", "name": nombre, "input": args}]
    usage = {"input_tokens": 10, "output_tokens": 5}
    mensaje = {"id": "m1", "type": "message", "role": "assistant", "model": "cm", "content": contenido}
    return 200, {**mensaje, "stop_reason": "tool_use", "stop_sequence": None, "usage": usage}


def openai_tool(nombre: str, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    cuerpo = openai_completion("", "tool_calls")
    funcion = {"name": nombre, "arguments": json.dumps(args)}
    cuerpo["choices"][0]["message"] |= {
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": funcion}],
    }
    return 200, cuerpo


ESTADO = {
    "consulta_id": "c1",
    "consulta": "Investigá INC-1051.",
    "decisiones": [],
    "contribuciones": [],
    "investigacion": {},
    "diagnostico": {},
    "validacion": {},
    "remaining_steps": 20,
}
DECISION = {"siguiente": "investigador", "motivo": "no hay evidencia", "instruccion": "Consultar INC-1051."}
INVESTIGACION = ArtefactoInvestigacion(
    consulta_id="c1",
    version=1,
    incidentes=[IncidenteAtribuido(ronda=1, incidente=INCIDENTES["INC-1051"])],
    nuevos_en_ultima_ronda=1,
)
DIAGNOSTICO = {
    "observaciones": [{"texto": "FATAL: sorry, too many clients already", "fuente": "INC-1051"}],
    "evidencia_suficiente": False,
    "faltantes": ["Falta un runbook sobre conexiones agotadas."],
}


async def con_servidor(
    monkeypatch: pytest.MonkeyPatch, guion: list[Any], provider: str, accion: Any
) -> tuple[Any, Any]:
    server = ScriptedServer(*guion)
    url = await server.start()
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    try:
        modelo = build_chat_model(make_config(provider, max_tokens=512))
        return await accion(modelo), server
    except Exception as exc:
        return exc, server
    finally:
        await server.stop()


async def decidir(modelo: Any) -> Any:
    return await supervisor.decidir(modelo, ESTADO, {}, secret=FAKE_KEY, wait_max_s=0)


async def analizar(modelo: Any) -> Any:
    return await analysis.analizar(modelo, "c1", "Investigá INC-1051.", "", INVESTIGACION, None, {}, wait_max_s=0)


async def test_supervisor_structured_decision_over_anthropic(monkeypatch):
    decision, server = await con_servidor(
        monkeypatch, [anthropic_tool("DecisionSupervisor", DECISION)], "anthropic", decidir
    )
    assert decision.destino == "investigador" and decision.regla is None
    (cuerpo,) = server.bodies
    assert [t["name"] for t in cuerpo["tools"]] == ["DecisionSupervisor"]
    assert cuerpo["tool_choice"] == {"type": "tool", "name": "DecisionSupervisor"}
    esquema = json.dumps(cuerpo["tools"][0]["input_schema"])
    assert all(d in esquema for d in ("investigador", "analista", "sintetizador", "cierre"))
    assert "Destinos admisibles ahora: investigador, cierre" in json.dumps(cuerpo["messages"], ensure_ascii=False)


async def test_supervisor_structured_decision_over_openai(monkeypatch):
    decision, server = await con_servidor(
        monkeypatch, [(200, openai_completion(json.dumps(DECISION)))], "openai", decidir
    )
    assert decision.destino == "investigador"
    (cuerpo,) = server.bodies
    assert cuerpo["response_format"]["type"] == "json_schema"
    assert cuerpo["response_format"]["json_schema"]["name"] == "DecisionSupervisor"


async def test_invalid_decision_is_retried_once_then_closes(monkeypatch):
    invalida = anthropic_tool("DecisionSupervisor", {"siguiente": "desplegar", "motivo": "x"})
    decision, server = await con_servidor(monkeypatch, [invalida, invalida], "anthropic", decidir)
    assert len(server.bodies) == 2
    assert decision.propuesta is None and decision.destino == "cierre"


async def test_auth_error_is_not_retried_redacted_and_closes_the_request(monkeypatch, tmp_path):
    error = {"type": "error", "error": {"type": "authentication_error", "message": f"invalid x-api-key {FAKE_KEY}"}}

    async def consultar(modelo: Any) -> Any:
        async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
            grafo = build_graph(modelo, build_tools(RetrieverSimulado(), INCIDENTES), saver, secret=FAKE_KEY)
            return await Orquestador(grafo, recursion_limit=RECURSION_LIMIT, secret=FAKE_KEY).consultar("Hola", "t")

    exc, server = await con_servidor(monkeypatch, [(401, error)], "anthropic", consultar)
    assert isinstance(exc, LLMAuthenticationError) and FAKE_KEY not in str(exc)
    assert exc.__cause__ is None and len(server.bodies) == 1
    async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
        grafo = build_graph(build_chat_model(make_config("anthropic")), build_tools(RetrieverSimulado(), {}), saver)
        hilo = await leer_hilo(grafo, "t")
    assert hilo["mensajes"][-1]["texto"] == MENSAJE_FALLO and hilo["pendiente"] == []


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
async def test_analyst_must_use_a_tool_and_delivers_a_diagnosis(monkeypatch, provider):
    guion = {"anthropic": anthropic_tool, "openai": openai_tool}[provider]("entregar_diagnostico", DIAGNOSTICO)
    (artefacto, llamadas), server = await con_servidor(monkeypatch, [guion], provider, analizar)
    assert artefacto.diagnostico.evidencia_suficiente is False and artefacto.basado_en_investigacion == 1
    assert [c.herramienta for c in llamadas] == ["entregar_diagnostico"]
    (cuerpo,) = server.bodies
    nombres = [t.get("name") or t["function"]["name"] for t in cuerpo["tools"]]
    assert nombres == ["cronologia", "verificar_cita", "entregar_diagnostico"]
    assert cuerpo["tool_choice"] == ({"type": "any"} if provider == "anthropic" else "required")
    assert "too many clients already" in json.dumps(cuerpo["messages"], ensure_ascii=False)
