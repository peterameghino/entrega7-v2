"""Grounding del orquestador: hipótesis rotuladas, transiciones no observadas y pasos con las palabras del runbook.

Regresión con el diagnóstico real de la versión inicial
(`resultados/orquestador/historial/version-inicial/corrida-2/`): su hipótesis afirmaba que la identidad «quedó» con
el rol Reader, algo que el incidente no dice. Sin LLM.
"""

import json

import pytest

from agent.tools import cargar_incidentes
from agents.synthesis import informe, problemas_del_informe
from agents.validation import TRANSICION_NO_OBSERVADA, afirmaciones_no_observadas, respaldo_lexico, validar
from rag.documents import DATA_DIR, PROJECT_ROOT
from state import ArtefactoDiagnostico, ArtefactoInvestigacion, Diagnostico, FragmentoAtribuido, IncidenteAtribuido

INICIAL = (
    PROJECT_ROOT / "resultados" / "orquestador" / "historial" / "version-inicial" / "corrida-2" / "a_delegacion.json"
)
INCIDENTES = cargar_incidentes()


def investigacion_de(traza: dict) -> ArtefactoInvestigacion:
    """La investigación real de la traza, con el texto completo de los runbooks citados (de `data/`)."""
    paso = next(p["investigacion"] for p in traza["pasos"] if "investigacion" in p)
    fragmentos = [
        FragmentoAtribuido(
            ronda=1,
            consulta="(traza)",
            id=f,
            documento=f.split("#")[0],
            texto=(DATA_DIR / f.split("#")[0]).read_text(encoding="utf-8"),
            similitud=None,
        )
        for f in paso["fragmentos"]
    ]
    incidentes = [IncidenteAtribuido(ronda=1, incidente=INCIDENTES[i]) for i in paso["incidentes"]]
    return ArtefactoInvestigacion(
        consulta_id="c1", version=1, incidentes=incidentes, fragmentos=fragmentos, nuevos_en_ultima_ronda=7
    )


def diagnostico_de(traza: dict, **cambios: object) -> ArtefactoDiagnostico:
    d = next(p["diagnostico"] for p in traza["pasos"] if "diagnostico" in p)
    campos = {k: d[k] for k in ("observaciones", "hipotesis", "pasos", "limitaciones", "evidencia_suficiente")}
    return ArtefactoDiagnostico(
        consulta_id="c1", version=1, basado_en_investigacion=1, diagnostico=Diagnostico(**(campos | cambios))
    )


@pytest.fixture(scope="module")
def inicial() -> dict:
    return json.loads(INICIAL.read_text(encoding="utf-8"))


def test_the_initial_version_reader_inference_is_now_rejected(inicial):
    inv = investigacion_de(inicial)
    resultado = validar("c1", inicial["consulta"], inv, diagnostico_de(inicial))
    assert not resultado.aprobado
    assert any("transiciones que su evidencia no dice (quedó, dejando)" in p for p in resultado.problemas)
    assert any("no está redactada como hipótesis" in p for p in resultado.problemas)
    # El rótulo de la sección no alcanza: el texto de la hipótesis afirmaba un cambio de estado.
    assert "tiene solo el rol Reader" in " ".join(INCIDENTES["INC-1038"].evidencia)
    assert "quedó" not in " ".join(t for i in INCIDENTES.values() for t in [*i.evidencia, *i.cambios_recientes])


def test_a_hedged_hypothesis_over_the_same_evidence_is_accepted(inicial):
    inv = investigacion_de(inicial)
    hipotesis = [
        {
            "texto": "Probablemente la identidad administrada de config-sync no puede leer secretos porque tiene solo "
            "el rol Reader, que no alcanza para leer el valor del secreto. Es probable que eso impida el arranque de "
            "config-sync y que la readiness de checkout-api devuelva 503 por esa dependencia.",
            "fuentes": ["INC-1038", "INC-1042", "keyvault-acceso-denegado.md#0"],
            "confianza": "media",
        }
    ]
    d = diagnostico_de(inicial, hipotesis=hipotesis)
    sin_paso_3 = [p for n, p in enumerate(d.diagnostico.pasos, 1) if n != 3]
    d = d.model_copy(update={"diagnostico": d.diagnostico.model_copy(update={"pasos": sin_paso_3})})
    assert validar("c1", inicial["consulta"], inv, d).aprobado


def test_step_must_use_the_words_of_its_runbook(inicial):
    inv = investigacion_de(inicial)
    resultado = validar("c1", inicial["consulta"], inv, diagnostico_de(inicial))
    # Versión inicial, paso 3: atribuía al runbook de readiness un propósito («config-sync lee secretos») que no dice.
    texto = diagnostico_de(inicial).diagnostico.pasos[2].texto
    assert "config-sync lee secretos" in texto
    assert respaldo_lexico(texto, [(DATA_DIR / "aks-readiness-probe.md").read_text(encoding="utf-8")]) < 0.8
    inventado = (
        diagnostico_de(inicial)
        .diagnostico.pasos[0]
        .model_copy(update={"texto": "Reiniciar el clúster completo y escalar config-sync a cinco réplicas."})
    )
    d = diagnostico_de(inicial)
    d = d.model_copy(update={"diagnostico": d.diagnostico.model_copy(update={"pasos": [inventado]})})
    problemas = validar("c1", inicial["consulta"], inv, d).problemas
    assert any(p.startswith("paso 1: solo el") for p in problemas)
    assert resultado is not None


def test_causal_claims_must_be_hedged_but_paraphrases_are_not_rejected(inicial):
    inv = investigacion_de(inicial)
    base = {"fuentes": ["INC-1038", "keyvault-acceso-denegado.md#0"], "confianza": "media"}
    parafrasis = {
        "texto": "Probablemente falta un rol de lectura. Este rol no es suficiente para leer secretos.",
        **base,
    }
    causa = {"texto": "Probablemente falta un rol. Esto impide que config-sync arranque.", **base}
    sin_marca = {"texto": "Falta el rol de lectura de secretos.", **base}
    for hipotesis, esperado in (
        (parafrasis, None),
        (causa, "afirma una causa como hecho"),
        (sin_marca, "no está redactada"),
    ):
        d = diagnostico_de(inicial, hipotesis=[hipotesis])
        problemas = [p for p in validar("c1", inicial["consulta"], inv, d).problemas if p.startswith("hipótesis")]
        assert (problemas == []) if esperado is None else any(esperado in p for p in problemas), (hipotesis, problemas)


def test_transition_guard_accepts_words_the_evidence_uses():
    apoyo = "el vault kv-checkout-demo pasó de access policies al modelo de permisos RBAC"
    assert afirmaciones_no_observadas("El vault pasó de access policies a RBAC.", apoyo) == []
    assert afirmaciones_no_observadas("La identidad quedó con el rol Reader.", apoyo) == ["quedó"]
    assert afirmaciones_no_observadas("Ya no tiene acceso al secreto.", apoyo) == ["Ya no tiene"]
    for texto in ("fue asignado el rol", "dejó de funcionar", "quedaron sin permisos", "pasó a tener"):
        assert TRANSICION_NO_OBSERVADA.search(texto), texto


def test_final_answer_labels_hypotheses_and_rechecks_transitions(inicial):
    inv = investigacion_de(inicial)
    d = diagnostico_de(inicial).diagnostico
    texto = informe(d)
    assert "- Hipótesis no confirmada (confianza alta): " in texto
    # El control final también detecta la transición si llegara a la respuesta.
    assert any("transiciones" in p for p in problemas_del_informe(texto, inv))
