"""Agente con ChatAnthropic y ChatOpenAI reales contra un servidor falso en 127.0.0.1. NO prueba las APIs reales.

Comprueba el formato de `bind_tools` y del resultado de herramienta en cada proveedor y cuántas solicitudes se hacen.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from agent import AgenteIncidentes, abrir_checkpointer, build_graph, build_tools, cargar_incidentes
from agent.prompts import MENSAJE_FALLO
from agent.runtime import leer_historial
from clients.langchain_client import build_chat_model
from errors import LLMAuthenticationError

from .conftest import FAKE_KEY, make_config
from .test_agent import FakeRetriever
from .test_extraction_http import ScriptedServer, openai_completion


def anthropic(*content: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    reason = "tool_use" if content[-1]["type"] == "tool_use" else "end_turn"
    usage = {"input_tokens": 10, "output_tokens": 5}
    mensaje = {"id": "m1", "type": "message", "role": "assistant", "model": "cm", "content": list(content)}
    return 200, {**mensaje, "stop_reason": reason, "stop_sequence": None, "usage": usage}


def openai_call(nombre: str, args: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    cuerpo = openai_completion("", "tool_calls")
    funcion = {"name": nombre, "arguments": json.dumps(args)}
    cuerpo["choices"][0]["message"] |= {
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": funcion}],
    }
    return 200, cuerpo


TEXTO = "orders-api sin conexiones [INC-1051]"
LLAMADA = ("obtener_incidente", {"incidente_id": "INC-1051"})
GUIONES = {
    "anthropic": [
        anthropic({"type": "tool_use", "id": "c1", "name": LLAMADA[0], "input": LLAMADA[1]}),
        anthropic({"type": "text", "text": TEXTO}),
    ],
    "openai": [openai_call(*LLAMADA), (200, openai_completion(TEXTO))],
}


async def correr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, guion: list) -> tuple[Any, Any]:
    server = ScriptedServer(*guion)
    url = await server.start()
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    try:
        async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
            tools = build_tools(FakeRetriever(), cargar_incidentes())
            modelo = build_chat_model(make_config(provider, max_tokens=256))
            grafo = build_graph(modelo, tools, saver, secret=FAKE_KEY, wait_max_s=0)
            return await AgenteIncidentes(grafo, secret=FAKE_KEY).preguntar("¿Qué pasa con INC-1051?", "t"), server
    except Exception as exc:
        return exc, server
    finally:
        await server.stop()


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
async def test_tool_roundtrip_over_local_http(monkeypatch, tmp_path, provider):
    traza, server = await correr(monkeypatch, tmp_path, provider, GUIONES[provider])
    assert traza["ruta"] == ["agente", "tools", "agente", "verificar"]
    assert traza["verificacion"]["tipo"] == "solo_incidente"
    assert len(server.bodies) == 2
    primero, segundo = server.bodies
    assert [t.get("name") or t["function"]["name"] for t in primero["tools"]] == [
        "obtener_incidente",
        "buscar_runbooks",
    ]
    assert "tool_choice" not in primero  # el modelo decide: no se fuerza ninguna herramienta
    assert "INC-[0-9]{4}" in json.dumps(primero["tools"])
    assert "too many clients already" in json.dumps(segundo["messages"])


async def test_auth_error_is_not_retried_and_closes_the_turn(monkeypatch, tmp_path):
    error = {"type": "error", "error": {"type": "authentication_error", "message": f"invalid x-api-key {FAKE_KEY}"}}
    exc, server = await correr(monkeypatch, tmp_path, "anthropic", [(401, error)])
    assert isinstance(exc, LLMAuthenticationError) and FAKE_KEY not in str(exc)
    assert exc.__cause__ is None and len(server.bodies) == 1
    async with abrir_checkpointer(tmp_path / "m.sqlite") as saver:
        assert (await leer_historial(saver, "t"))[-1].text == MENSAJE_FALLO
