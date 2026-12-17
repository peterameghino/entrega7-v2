"""Módulo 4, evaluación: aritmética de Precision@k / Recall@k, casos borde, Golden Set y evaluate.py de punta a punta
con un RAGSystem sobre el doble de Pinecone. No usa resultados en vivo."""

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

import evaluate
from errors import KnowledgeBaseError
from evaluate import (
    GoldenSet,
    load_golden_set,
    precision_at_k,
    recall_at_k,
    top_k_unique,
    validate_labels,
)
from rag.documents import DATA_DIR, get_encoding, load_recursive_chunks
from rag.hybrid import RAGSystem
from rag.pinecone_store import PineconeSettings, ingest_pinecone, open_index

from .pinecone_fakes import FakePinecone
from .rag_fakes import KeywordEmbeddings, WordEncoding

# --- Métricas ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("retrieved", "relevant", "precision", "recall"),
    [
        (["a", "b", "c", "d", "e"], ["a", "c"], 2 / 5, 1.0),  # todos los relevantes en el top-5
        (["x", "a", "y", "z", "w"], ["a", "b", "c"], 1 / 5, 1 / 3),
        (["x", "y", "z", "w", "v"], ["a"], 0.0, 0.0),  # ningún acierto
        (["a"], ["a", "b"], 1 / 5, 1 / 2),  # menos de k recuperados: P@5 sigue dividiendo por 5
        ([], ["a"], 0.0, 0.0),
        (["a", "a", "b", "b", "c"], ["a", "b"], 2 / 5, 1.0),  # duplicados: cuentan una vez
        (["x", "y", "z", "w", "v", "a"], ["a"], 0.0, 0.0),  # un relevante en el puesto 6 no cuenta
        (["a", "b", "c", "d", "e"], ["a", "b", "c", "d", "e"], 1.0, 1.0),
    ],
)
def test_precision_and_recall_at_5(retrieved, relevant, precision, recall):
    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(precision)
    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(recall)


def test_metric_edge_cases():
    assert top_k_unique(["a", "b", "a", "c"], 2) == ["a", "b"]
    with pytest.raises(ValueError, match="k"):
        precision_at_k(["a"], ["a"], 0)
    with pytest.raises(ValueError, match="sin chunks relevantes"):
        recall_at_k(["a"], [], 5)


# --- Golden Set ----------------------------------------------------------------------------------------------------


def test_golden_set_has_five_chunk_level_questions_with_known_sources():
    golden = load_golden_set()
    assert golden.k == 5 and golden.granularidad == "chunk" and len(golden.preguntas) == 5
    assert golden.chunking.splitter == "RecursiveCharacterTextSplitter"
    assert any(len(p.documentos_fuente) > 1 for p in golden.preguntas)  # al menos una pregunta multi-documento
    for p in golden.preguntas:
        assert {r.chunk_id.rsplit("#", 1)[0] for r in p.relevantes} == set(p.documentos_fuente)
        assert all((DATA_DIR / d).is_file() for d in p.documentos_fuente)


def test_golden_labels_match_the_real_corpus_and_chunking():
    try:
        encoding = get_encoding()  # tokenizador real (tiktoken lo descarga una vez, sin credenciales)
    except KnowledgeBaseError:
        pytest.skip("tokenizador cl100k_base no disponible sin conexión")
    validate_labels(load_golden_set(), load_recursive_chunks(DATA_DIR, encoding))


def test_stale_labels_are_rejected(tmp_path: Path):
    golden = load_golden_set()
    chunks = load_recursive_chunks(DATA_DIR, WordEncoding(), chunk_size=120, overlap=20)
    with pytest.raises(KnowledgeBaseError, match="no corresponde al corpus actual"):
        validate_labels(golden, chunks)  # otro chunking: la evidencia ya no está en esos ids
    data = golden.model_dump()
    data["chunking"]["chunk_size"] = 500
    with pytest.raises(KnowledgeBaseError, match=r"chunking\.chunk_size=500"):
        validate_labels(GoldenSet.model_validate(data), chunks)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["preguntas"][0].update(documentos_fuente=["otro.md"]), "documentos_fuente"),
        (lambda d: d["preguntas"][1].update(id="q1"), "repetidos"),
        (lambda d: d["preguntas"][0].update(relevantes=[]), "relevantes"),
        (lambda d: d.update(granularidad="documento"), "granularidad"),
    ],
)
def test_invalid_golden_sets_are_rejected(tmp_path: Path, mutate, message):
    data = json.loads(evaluate.GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match=message):
        load_golden_set(path)


# --- evaluate.py de punta a punta (offline) ------------------------------------------------------------------------


@pytest.fixture
def offline(tmp_path: Path):
    """RAGSystem sobre el doble de Pinecone y un Golden Set etiquetado para ESTE chunking de prueba."""
    chunks = load_recursive_chunks(DATA_DIR, WordEncoding(), chunk_size=120, overlap=20)
    index = open_index(FakePinecone(), PineconeSettings(api_key=SecretStr("fake")), create=True)
    emb = KeywordEmbeddings(dimension=768)
    ingest_pinecone(emb, index, chunks)
    system = RAGSystem.from_pinecone(index, emb, chunks, namespace="runbooks")
    acr = next(c for c in chunks if "AcrPull" in c.texto)
    lock = next(c for c in chunks if "force-unlock" in c.texto)
    data = json.loads(evaluate.GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    data["chunking"]["chunk_size"], data["chunking"]["chunk_overlap"] = 600, 80
    data["preguntas"] = [
        {
            "id": "acr",
            "pregunta": "AcrPull",
            "documentos_fuente": [acr.documento],
            "relevantes": [{"chunk_id": acr.id, "evidencia": "AcrPull"}],
        },
        {
            "id": "lock",
            "pregunta": "terraform force-unlock lease estado",
            "documentos_fuente": [lock.documento],
            "relevantes": [{"chunk_id": lock.id, "evidencia": "force-unlock"}],
        },
    ]
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return system, path


async def test_evaluate_reports_per_question_and_mean_metrics(offline):
    system, path = offline
    golden = load_golden_set(path)
    result = await evaluate.evaluate(system, golden, "hibrido")
    rows = {r["id"]: r for r in result["preguntas"]}
    assert rows["acr"]["recall"] == 1.0 and rows["acr"]["precision"] == pytest.approx(1 / 5)
    assert rows["lock"]["recall"] == 1.0
    assert all(len(r["recuperados"]) <= 5 for r in rows.values())
    assert result["recall_medio"] == pytest.approx((rows["acr"]["recall"] + rows["lock"]["recall"]) / 2)
    semantic = await evaluate.evaluate(system, golden, "semantico")
    assert {r["id"]: r["recall"] for r in semantic["preguntas"]}["acr"] == 0.0  # lo aporta solo BM25


def test_evaluate_cli_prints_summary_and_writes_json(offline, capsys, tmp_path: Path):
    system, path = offline
    out_file = tmp_path / "resultados.json"
    argv = ["--golden", str(path), "--modo", "todos", "--salida", str(out_file)]
    assert evaluate.main(argv, system=system) == 0
    out = capsys.readouterr().out
    for text in ("Modo: hibrido", "Modo: semantico", "Modo: lexico", "P@5", "R@5", "media"):
        assert text in out
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert [r["modo"] for r in saved] == ["hibrido", "semantico", "lexico"]


def test_evaluate_cli_rejects_labels_that_do_not_match_the_corpus(offline, capsys):
    system, _ = offline
    assert evaluate.main([], system=system) == 2  # golden_set.json real vs chunking de prueba
    assert "no corresponde al corpus actual" in capsys.readouterr().err


def test_evaluate_cli_without_pinecone_key_is_a_configuration_error(capsys):
    assert evaluate.main([]) == 2
    assert "PINECONE_API_KEY" in capsys.readouterr().err
