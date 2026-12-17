"""Benchmark del corpus ampliado: etiquetas, separación ajuste/evaluación, fusión, elección y evidencia guardada.

Los archivos de `resultados/` se verifican recalculándolos, sin credenciales (requiere la tabla de tiktoken).
"""

import json
from collections import Counter
from pathlib import Path

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

import comparar_pesos as cp
from errors import KnowledgeBaseError
from evaluate import load_golden_set, precision_at_k, recall_at_k, validate_labels
from rag.documents import CORPUS_AMPLIADO, PROJECT_ROOT, Chunk, get_encoding, load_corpus
from rag.hybrid import RAGSystem

RESULTADOS = PROJECT_ROOT / "resultados"


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    try:
        return load_corpus(CORPUS_AMPLIADO, get_encoding())
    except KnowledgeBaseError as exc:
        if "tokenizador" not in str(exc):
            raise
        pytest.skip("tokenizador cl100k_base no disponible sin conexión")


class FixedRetriever(BaseRetriever):
    ids: list[str]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=i, metadata={"chunk_id": i, "similitud": 0.5}) for i in self.ids]


# --- Conjuntos -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [cp.AJUSTE_PATH, cp.EVALUACION_PATH])
def test_labels_match_the_extended_corpus(path: Path, chunks):
    validate_labels(load_golden_set(path), chunks, min_tokens=500)
    with pytest.raises(KnowledgeBaseError, match="min_tokens"):
        validate_labels(load_golden_set(path), chunks)  # no son etiquetas del corpus original


def test_sets_are_disjoint_and_varied():
    ajuste, evaluacion, original = (load_golden_set(p) for p in (cp.AJUSTE_PATH, cp.EVALUACION_PATH, _golden()))
    textos = [p.pregunta for g in (ajuste, evaluacion, original) for p in g.preguntas]
    assert len(set(textos)) == len(textos)  # ninguna pregunta se repite entre conjuntos
    for golden in (ajuste, evaluacion):
        assert all(n >= 4 for n in Counter(p.tipo for p in golden.preguntas).values())
        assert {p.tipo for p in golden.preguntas} == {"identificador", "parafrasis", "multi_documento"}
        assert all((len(p.documentos_fuente) > 1) == (p.tipo == "multi_documento") for p in golden.preguntas)


def _golden() -> Path:
    return PROJECT_ROOT / "golden_set.json"


# --- Fusión y elección ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("pesos", cp.PESOS)
async def test_offline_fusion_equals_rag_system(pesos):
    """`fusionar` debe reproducir exactamente lo que devuelve RAGSystem con los mismos pesos."""
    words = ["alfa", "beta", "gamma", "delta"]
    local = [Chunk(f"d{i}.md", "t", 0, 1, f"{words[i % 4]} comun texto{i} " * (i + 1), 10) for i in range(8)]
    semantic = [local[i].id for i in (5, 2, 7, 0)]
    system = RAGSystem(FixedRetriever(ids=semantic), local, weights=pesos, min_lexical_terms=1)
    lexical = [d.metadata["chunk_id"] for d in await system.lexical.ainvoke("alfa comun")]
    assert lexical and set(lexical) != set(semantic)
    live = [f.id for f in await system.aretrieve("alfa comun")]
    assert cp.fusionar(semantic, lexical, pesos)[:5] == live


def test_weights_change_the_order():
    assert cp.fusionar(["a"], ["b"], (0.7, 0.3)) == ["a", "b"]
    assert cp.fusionar(["a"], ["b"], (0.3, 0.7)) == ["b", "a"]
    assert cp.fusionar(["a", "c"], ["b", "c"], (0.5, 0.5))[0] == "c"  # las dos listas suman


def _resultado(**valores):
    base = {cp.nombre(w): {"media": {"recall": 0.5, "mrr": 0.5}} for w in cp.PESOS}
    for k, (recall, mrr) in valores.items():
        base[k.replace("_", ".").replace("x", "/")] = {"media": {"recall": recall, "mrr": mrr}}
    return base


def test_selection_rule_is_deterministic():
    assert cp.elegir(_resultado()) == (0.5, 0.5)  # empate total: la más cercana a pesos iguales
    assert cp.elegir(_resultado(**{"0_3x0_7": (0.6, 0.1)})) == (0.3, 0.7)  # primero Recall@5
    assert cp.elegir(_resultado(**{"0_7x0_3": (0.5, 0.6)})) == (0.7, 0.3)  # después MRR
    assert cp.elegir(_resultado(**{"0_4x0_6": (0.6, 0.5), "0_6x0_4": (0.6, 0.5)})) == (0.4, 0.6)  # la primera


def test_reciprocal_rank():
    assert cp.reciprocal_rank(["x", "a", "b"], ["a", "b"]) == 0.5
    assert cp.reciprocal_rank(["x"], ["a"]) == 0.0


# --- Evidencia guardada --------------------------------------------------------------------------------------------


def _load(name: str):
    return json.loads((RESULTADOS / name).read_text(encoding="utf-8"))


def test_saved_weight_comparison_is_recomputable(chunks, tmp_path: Path, capsys):
    data = _load("comparacion_pesos.json")
    path = RESULTADOS / "comparacion_pesos.json"
    assert cp.main(["--verificar", str(path)]) == 0
    data["resultados"]["evaluacion"]["0.5/0.5"]["media"]["recall"] += 0.01
    (tmp_path / "x.json").write_text(json.dumps(data), encoding="utf-8")
    assert cp.main(["--verificar", str(tmp_path / "x.json")]) == 1  # detecta una alteración
    (tmp_path / "y.json").write_text("{}", encoding="utf-8")
    assert cp.main(["--verificar", str(tmp_path / "y.json")]) == 2


async def test_saved_lexical_candidates_come_from_the_current_corpus(chunks):
    data = _load("comparacion_pesos.json")
    system = RAGSystem(FixedRetriever(ids=[]), chunks)
    for conjunto, golden in cp.cargar_sets().items():
        for p in golden.preguntas:
            lexical = [d.metadata["chunk_id"] for d in await system.lexical.ainvoke(p.pregunta)]
            assert lexical == data["candidatos"][conjunto][p.id]["lexico"], p.id
    known = {c.id for c in chunks}
    assert all(set(c["semantico"]) <= known for s in data["candidatos"].values() for c in s.values())


@pytest.mark.parametrize(
    ("archivo", "golden"),
    [("evaluacion_original.json", _golden()), ("evaluacion_ampliado.json", cp.EVALUACION_PATH)],
)
def test_saved_evaluations_match_their_labels_and_arithmetic(archivo: str, golden: Path):
    labels = {p.id: [r.chunk_id for r in p.relevantes] for p in load_golden_set(golden).preguntas}
    results = _load(archivo)
    assert [r["modo"] for r in results] == ["hibrido", "semantico", "lexico"]
    for r in results:
        assert {f["id"]: f["relevantes"] for f in r["preguntas"]} == labels
        for f in r["preguntas"]:
            assert f["precision"] == pytest.approx(precision_at_k(f["recuperados"], f["relevantes"], 5))
            assert f["recall"] == pytest.approx(recall_at_k(f["recuperados"], f["relevantes"], 5))
        n = len(labels)
        assert r["precision_media"] == pytest.approx(sum(f["precision"] for f in r["preguntas"]) / n)
        assert r["recall_medio"] == pytest.approx(sum(f["recall"] for f in r["preguntas"]) / n)


def test_saved_original_evaluation_reproduces_the_published_results():
    medias = {r["modo"]: (r["precision_media"], r["recall_medio"]) for r in _load("evaluacion_original.json")}
    published = {"hibrido": (0.24, 0.90), "semantico": (0.24, 0.90), "lexico": (0.28, 1.00)}
    for modo, values in published.items():
        assert medias[modo] == pytest.approx(values)


def test_evaluate_and_weight_comparison_agree():
    """evaluate.py (RAGSystem en vivo) y comparar_pesos.py (fusión recalculada) deben dar el mismo top-5."""
    evaluation = {r["modo"]: r for r in _load("evaluacion_ampliado.json")}
    comparison = _load("comparacion_pesos.json")["resultados"]["evaluacion"]
    for modo, variante in (("hibrido", "0.5/0.5"), ("semantico", "semantico"), ("lexico", "lexico")):
        a = {f["id"]: f["recuperados"] for f in evaluation[modo]["preguntas"]}
        assert a == {f["id"]: f["recuperados"] for f in comparison[variante]["preguntas"]}


@pytest.mark.parametrize("sistema", ["local", "hibrido"])
def test_saved_llm_verification_passed_and_is_bounded(sistema: str):
    report = _load(f"verificacion_llm_{sistema}.json")
    assert report["sistema"] == sistema and report["ok"] is all(c["ok"] for c in report["casos"])
    for c in report["casos"]:
        assert c["ok"] is all(c["aserciones"].values())
        assert set(c.get("fuentes", [])) <= {f["id"] for f in c.get("recuperados", [])}
        assert c["llamadas_llm"] <= 1
    assert report["llamadas_llm"] == sum(c["llamadas_llm"] for c in report["casos"])
