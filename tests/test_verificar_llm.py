"""verificar_llm.py sin red: las aserciones aceptan lo correcto y rechazan cada desvío; conteo de llamadas y reporte."""

import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import verificar_llm as v
from errors import LLMTimeoutError
from rag.schemas import MENSAJE_ABSTENCION, Fuente, RespuestaRAG

CASOS = {c.id: c for c in v.CASOS}
AZURE = Fuente(id="azure-api-throttling.md#0", documento="azure-api-throttling.md", fragmento=0, similitud=0.58)
OTRA = Fuente(id="cicd-pipeline-failures.md#0", documento="cicd-pipeline-failures.md", fragmento=0, similitud=0.4)
TEXTO = "Respetar Retry-After; si no, backoff con jitter: 2, 4, 8 y 16 segundos, máximo 5 reintentos."


def fundamentada(texto: str = TEXTO, fuentes=(AZURE,), sin_respaldo=()) -> RespuestaRAG:
    return RespuestaRAG(
        pregunta="p",
        respuesta=texto,
        evidencia_suficiente=True,
        fuentes=list(fuentes),
        aspectos_sin_respaldo=list(sin_respaldo),
        recuperados=[AZURE, OTRA],
    )


def abstencion(recuperados=(OTRA,)) -> RespuestaRAG:
    return RespuestaRAG(
        pregunta="p",
        respuesta=MENSAJE_ABSTENCION,
        evidencia_suficiente=False,
        fuentes=[],
        recuperados=list(recuperados),
    )


def falla(caso: str, r: RespuestaRAG, llamadas: int) -> set[str]:
    return {k for k, ok in v.comprobar(CASOS[caso], r, llamadas).items() if not ok}


def test_there_is_one_grounded_case_two_traps_and_one_unrelated():
    assert sorted(c.tipo for c in v.CASOS) == ["ajena", "fundamentada", "trampa", "trampa"]


def test_correct_answers_pass():
    assert not falla("http-429", fundamentada(), 1)
    assert not falla("kafka", abstencion(), 1)
    assert not falla("cosmos-ru", abstencion(), 1)
    assert not falla("paella", abstencion(()), 0)


@pytest.mark.parametrize(
    ("caso", "respuesta", "llamadas", "esperado"),
    [
        ("http-429", fundamentada(fuentes=(OTRA,)), 1, "cita_el_documento_esperado"),
        ("http-429", fundamentada("Esperar un rato y reintentar."), 1, "dato_1"),
        ("http-429", fundamentada(TEXTO.replace("2, 4, 8 y 16", "5, 10 y 15")), 1, "dato_2"),
        ("http-429", fundamentada(sin_respaldo=("x",)), 1, "sin_aspectos_sin_respaldo"),
        ("http-429", abstencion(), 1, "evidencia_suficiente"),
        ("http-429", fundamentada(), 2, "una_llamada_al_llm"),
        ("kafka", fundamentada(), 1, "abstencion_exacta"),
        ("kafka", abstencion(()), 0, "contexto_recuperado"),  # si no llegó al modelo, la trampa no probó nada
        ("paella", abstencion(()), 1, "cero_llamadas_al_llm"),
        ("paella", abstencion(), 0, "sin_contexto"),
    ],
)
def test_each_deviation_is_detected(caso, respuesta, llamadas, esperado):
    assert esperado in falla(caso, respuesta, llamadas)


class FakeSystem:
    """Responde según el caso y simula la llamada al modelo en el contador."""

    def __init__(self, contador: v.Contador, override: dict | None = None) -> None:
        self.contador, self.override = contador, override or {}

    async def answer(self, pregunta: str) -> RespuestaRAG:
        caso = next(c for c in v.CASOS if c.pregunta == pregunta)
        if caso.tipo != "ajena":
            self.contador.llamadas += 1
        result = self.override.get(caso.id) or (
            fundamentada() if caso.tipo == "fundamentada" else abstencion(() if caso.tipo == "ajena" else (OTRA,))
        )
        if isinstance(result, Exception):
            raise result
        return result


@pytest.mark.parametrize(
    ("override", "code"),
    [({}, 0), ({"kafka": fundamentada("Kafka se replica con MirrorMaker.")}, 1), ({"kafka": LLMTimeoutError("t")}, 1)],
)
async def test_run_exit_code_and_report(override, code, tmp_path: Path):
    contador = v.Contador()
    out = tmp_path / "r" / "reporte.json"
    args = v.parse_args(["--repeticiones", "2", "--salida", str(out)])
    assert await v.run(args, FakeSystem(contador, override), contador) == code
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["ok"] is (code == 0)
    assert report["llamadas_llm"] == 6 and len(report["casos"]) == 8
    assert all(c["llamadas_llm"] <= 1 for c in report["casos"])


async def test_counter_counts_real_model_calls_and_tokens():
    usage = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    contador = v.Contador()
    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok", usage_metadata=usage)]), callbacks=[contador])
    await model.ainvoke("hola")
    assert (contador.llamadas, contador.tokens_entrada, contador.tokens_salida) == (1, 7, 3)


def test_missing_configuration_is_exit_2(capsys):
    assert v.main([]) == 2
    assert "LLM_PROVIDER" in capsys.readouterr().err


def test_repetitions_are_bounded():
    with pytest.raises(SystemExit):
        v.parse_args(["--repeticiones", "4"])
