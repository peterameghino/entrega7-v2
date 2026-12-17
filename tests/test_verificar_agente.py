"""verificar_agente.py sin red: acepta trazas correctas, detecta cada desvío, respeta el presupuesto y recalcula."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import verificar_agente as v
from rag.schemas import MENSAJE_ABSTENCION

RAIZ = Path(v.__file__).parent
EVIDENCIA = RAIZ / "resultados" / "agente"


def trazas() -> v.Trazas:
    return copy.deepcopy(v.cargar(EVIDENCIA))


def fallan(caso: str, t: v.Trazas) -> set[str]:
    return {k for k, ok in v.comprobar(caso, t).items() if not ok}


def test_published_evidence_passes_and_matches_its_summary():
    resumen = json.loads((EVIDENCIA / "resumen.json").read_text(encoding="utf-8"))
    assert v.resumir(trazas()) == resumen
    assert resumen["ok"] and resumen["llamadas_llm"] <= v.PRESUPUESTO


def test_published_evidence_is_real_and_has_no_private_data():
    assert all(t["ejecucion"]["modelo"] != "simulado" for t in trazas().values())
    for ruta in EVIDENCIA.glob("*.json"):
        texto = ruta.read_text(encoding="utf-8")
        assert not any(x in texto for x in ("sk-", "api_key", "Eres un copiloto", ":\\\\", "/home/"))


def test_published_fragment_ids_exist_in_the_corpus():
    archivos = {p.name for p in (RAIZ / "data").iterdir()}
    ids = {f for t in trazas().values() for f in t["verificacion"]["fuentes"]}
    assert ids and all(i.split("#")[0] in archivos for i in ids)


def cambiar(t: dict[str, Any], **campos: Any) -> None:
    for k, valor in campos.items():
        if k in ("tipo", "fuentes"):
            t["verificacion"][k] = valor
        else:
            t[k] = valor


@pytest.mark.parametrize(
    ("caso", "campos", "esperado"),
    [
        ("a_multipaso", {"tipo": "directa"}, "respuesta_fundamentada"),
        ("a_multipaso", {"fuentes": []}, "cita_el_runbook_de_la_causa"),
        ("a_multipaso", {"ruta": ["agente", "tools", "agente"]}, "ciclo_al_menos_dos_veces"),
        ("a_multipaso", {"herramientas": []}, "una_herramienta_invocada_dos_veces"),
        ("a_multipaso", {"pasos": []}, "inc_1038_se_pide_despues_de_observarlo"),
        ("a_multipaso", {"respuesta": "Asignar Owner."}, "contiene_el_rol_del_runbook"),
        ("b_reinicio", {"checkpoint_recuperado": None}, "retoma_el_checkpoint_de_a"),
        ("b_reinicio", {"historial_recuperado": []}, "recupera_todos_los_mensajes"),
        ("b_reinicio", {"respuesta": "No lo sé"}, "recuerda_incidente_y_servicio"),
        ("c_aislamiento", {"historial_recuperado": [{"rol": "human"}]}, "sin_historial"),
        ("c_aislamiento", {"respuesta": "INC-1042"}, "no_conoce_la_otra_conversacion"),
        ("d_inexistente", {"pasos": []}, "consulto_la_herramienta"),
        ("d_inexistente", {"tipo": "fundamentada"}, "informa_o_pide_aclaracion"),
        ("e_sin_evidencia", {"tipo": "fundamentada"}, "abstencion_exacta"),
        ("e_sin_evidencia", {"respuesta": MENSAJE_ABSTENCION + " Usar MirrorMaker."}, "abstencion_exacta"),
        ("e_sin_evidencia", {"herramientas": []}, "busco_en_los_runbooks"),
    ],
)
def test_each_deviation_is_detected(caso, campos, esperado):
    t = trazas()
    assert fallan(caso, t) == set()
    cambiar(t[caso], **campos)
    assert esperado in fallan(caso, t)


def test_same_process_does_not_count_as_a_restart():
    t = trazas()
    t["b_reinicio"]["ejecucion"]["pid"] = t["a_multipaso"]["ejecucion"]["pid"]
    assert fallan("b_reinicio", t) == {"otro_proceso"}


def test_missing_or_failed_trace_is_a_failure():
    assert fallan("a_multipaso", {}) == {"sin_error"}
    assert fallan("a_multipaso", {"a_multipaso": {"error": "LLMTimeoutError"}}) == {"sin_error"}


def test_budget_is_shared_across_cases_and_stops(tmp_path):
    maximos = []

    def correr(caso: v.Caso, destino: Path, memoria: Path, maximo: int) -> None:
        maximos.append(maximo)
        traza = {"error": "x", "llamadas_llm": maximo, "tokens_entrada": 1, "tokens_salida": 1}
        destino.write_text(json.dumps(traza), encoding="utf-8")

    assert v.main(["--salida", str(tmp_path), "--presupuesto", "11"], correr) == 1
    assert maximos == [8, 3]
    assert json.loads((tmp_path / "resumen.json").read_text(encoding="utf-8"))["llamadas_llm"] == 11


def test_optional_stop_after_the_first_failure_saves_requests(tmp_path):
    corridos = []

    def correr(caso: v.Caso, destino: Path, memoria: Path, maximo: int) -> None:
        corridos.append(caso.id)
        traza = {"error": "x", "llamadas_llm": 1, "tokens_entrada": 1, "tokens_salida": 1}
        destino.write_text(json.dumps(traza), encoding="utf-8")

    assert v.main(["--salida", str(tmp_path), "--detener-al-fallar"], correr) == 1
    assert corridos == ["a_multipaso"]


def test_a_case_without_trace_stops_the_run(tmp_path, capsys):
    assert v.main(["--salida", str(tmp_path)], lambda *a: None) == 1
    assert capsys.readouterr().out.count("===") == 1


def test_one_case_can_be_rerun_keeping_the_others(tmp_path):
    for caso, t in trazas().items():
        (tmp_path / f"{caso}.json").write_text(json.dumps(t), encoding="utf-8")
    nueva = trazas()["e_sin_evidencia"]
    corridos = []

    def correr(caso: v.Caso, destino: Path, memoria: Path, maximo: int) -> None:
        corridos.append(caso.id)
        destino.write_text(json.dumps(nueva), encoding="utf-8")

    assert v.main(["--salida", str(tmp_path), "--caso", "e_sin_evidencia"], correr) == 0
    assert corridos == ["e_sin_evidencia"]
    with pytest.raises(SystemExit):
        v.main(["--salida", str(tmp_path), "--caso", "b_reinicio"], correr)


def test_stale_traces_are_not_reused(tmp_path):
    (tmp_path / "a_multipaso.json").write_text(json.dumps(trazas()["a_multipaso"]), encoding="utf-8")
    assert v.main(["--salida", str(tmp_path)], lambda *a: None) == 1


def test_recompute_makes_no_calls(capsys):
    assert v.main(["--recalcular", str(EVIDENCIA)], lambda *a: pytest.fail("no debe ejecutar")) == 0
    assert "OK    a_multipaso" in capsys.readouterr().out


def test_budget_must_be_positive(tmp_path):
    assert v.main(["--salida", str(tmp_path), "--presupuesto", "0"], lambda *a: pytest.fail("x")) == 2
