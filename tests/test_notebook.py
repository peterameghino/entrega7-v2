"""`demo_orquestador.ipynb`: estructura, salidas guardadas coherentes con la evidencia real y sin datos sensibles.

No ejecuta el notebook (eso necesitaría Jupyter); comprueba lo que se publica.
"""

import json
import re

from rag.documents import PROJECT_ROOT

NOTEBOOK = PROJECT_ROOT / "demo_orquestador.ipynb"
EVIDENCIA = PROJECT_ROOT / "resultados" / "orquestador"


def _celdas() -> list[dict]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _salida(celda: dict) -> str:
    return "".join("".join(o.get("text", "")) for o in celda.get("outputs", []))


def test_notebook_was_executed_in_order_without_errors():
    codigo = [c for c in _celdas() if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in codigo] == list(range(1, len(codigo) + 1))
    assert not [o for c in codigo for o in c.get("outputs", []) if o["output_type"] == "error"]
    assert not [o for c in codigo for o in c.get("outputs", []) if o.get("name") == "stderr"]


def test_saved_outputs_match_the_authentic_evidence():
    a = json.loads((EVIDENCIA / "a_delegacion.json").read_text(encoding="utf-8"))
    salidas = "\n".join(_salida(c) for c in _celdas() if c["cell_type"] == "code")
    assert f"Ruta: {' -> '.join(a['ruta'])}" in salidas
    assert a["ejecucion"]["huella_codigo"] in salidas and a["respuesta"] in salidas
    c = json.loads((EVIDENCIA / "c_sin_evidencia.json").read_text(encoding="utf-8"))
    assert f"Ruta: {' -> '.join(c['ruta'])}" in salidas and c["respuesta"][:700] in salidas
    assert "Resultado: evidencia_insuficiente / evidencia_insuficiente_declarada" in salidas
    assert "c_sin_evidencia: OK" in salidas and "{'refinamiento_real_observado': True}" in salidas
    assert "Ejecución real desactivada (EJECUTAR = False)." in salidas  # la sección paga no se ejecutó


def test_notebook_labels_simulated_and_real_content_and_has_no_sensitive_data():
    texto = NOTEBOOK.read_text(encoding="utf-8")
    markdown = "\n".join("".join(c["source"]) for c in _celdas() if c["cell_type"] == "markdown")
    for rotulo in ("SIMULADO", "auténticas", "no se ejecutó"):
        assert rotulo in markdown
    assert not re.search(r"[A-Za-z]:[\\/]+Users|/home/|sk-ant-|ANTHROPIC_API_KEY=\S", texto)
