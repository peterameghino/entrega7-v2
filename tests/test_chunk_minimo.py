"""Tamaño mínimo de chunk: ningún chunk queda por debajo de 500 tokens salvo un documento que entero es más corto.

Cubre los dos chunkings (ventanas del Módulo 3 y recursivo del corpus ampliado), la integridad de caracteres y que el
corpus original del Módulo 4 no cambia.
"""

import itertools
import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from errors import ConfigurationError, KnowledgeBaseError
from rag.documents import (
    CORPUS_AMPLIADO,
    CORPUS_ORIGINAL,
    MIN_CHUNK_TOKENS,
    PROJECT_ROOT,
    Corpus,
    clean_text,
    discover_documents,
    get_encoding,
    load_chunks,
    load_corpus,
    load_recursive_chunks,
    merge_short_chunks,
    recursive_splitter,
    split_tokens,
)
from rag.pinecone_store import PineconeSettings, corpus_namespace, ingest_pinecone, open_index, verify_corpus

from .pinecone_fakes import FakePinecone
from .rag_fakes import KeywordEmbeddings, WordEncoding


@pytest.fixture(scope="module")
def real_encoding():
    try:
        return get_encoding()
    except KnowledgeBaseError:
        pytest.skip("tokenizador cl100k_base no disponible sin conexión")


def words(n: int, start: int = 0) -> str:
    return " ".join(f"w{i}" for i in range(start, start + n))


# --- Ventanas (Módulo 3) -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (20, [20]),  # documento corto: un único chunk, no hay con qué unirlo
        (499, [499]),
        (500, [500]),
        (501, [501]),  # la cola (51 tokens con solapamiento) se une a la ventana anterior
        (949, [949]),  # máximo posible de un chunk unido
        (950, [500, 500]),  # la segunda ventana llega justo al mínimo
        (951, [500, 501]),
        (1200, [500, 750]),
        (1400, [500, 500, 500]),
    ],
)
def test_short_tail_is_merged_into_the_previous_window(total, expected):
    chunks = split_tokens(words(total), WordEncoding(), min_tokens=500)
    assert [n for _, n in chunks] == expected


@pytest.mark.parametrize("total", range(1, 2400, 37))
def test_windows_keep_coverage_overlap_and_bounds(total):
    chunks = split_tokens(words(total), WordEncoding(), min_tokens=500)
    assert all(500 <= n <= 949 for _, n in chunks) or len(chunks) == 1
    for (a, _), (b, _) in itertools.pairwise(chunks):
        assert a.split()[-50:] == b.split()[:50]  # el solapamiento exacto se conserva
    joined = chunks[0][0].split() + [w for t, _ in chunks[1:] for w in t.split()[50:]]
    assert joined == words(total).split()  # sin huecos ni texto repetido dentro de un chunk


@pytest.mark.parametrize("minimum", [501, -1])
def test_minimum_is_validated(minimum: int):
    with pytest.raises(ValueError, match="min_tokens"):
        split_tokens("a b", WordEncoding(), min_tokens=minimum)


def test_without_minimum_the_original_windows_are_unchanged():
    assert [n for _, n in split_tokens(words(1200), WordEncoding())] == [500, 500, 300]


def test_module_3_chunking_has_no_chunk_below_the_minimum(real_encoding):
    for data_dir in CORPUS_AMPLIADO.dirs:
        chunks = load_chunks(data_dir, real_encoding)
        texts = {p.name: clean_text(p.read_text(encoding="utf-8")) for p in discover_documents(data_dir)}
        assert all(c.tokens >= MIN_CHUNK_TOKENS for c in chunks)
        assert all(c.texto in texts[c.documento] for c in chunks)  # subcadena exacta: no se alteran caracteres
        assert {c.documento for c in chunks} == set(texts)


# --- Recursivo (corpus ampliado) -----------------------------------------------------------------------------------


def is_covered(text: str, parts: list[str]) -> bool:
    """Las partes, en orden, cubren todo el texto salvo espacios en blanco."""
    end = start = 0
    for part in parts:
        start = text.index(part, start)
        if text[end:start].strip():
            return False
        end = max(end, start + len(part))
        start += 1
    return not text[end:].strip()


@pytest.mark.parametrize("sizes", [[30], [80, 5], [5, 5, 5], [80, 5, 90, 3], [10, 95, 10, 95, 10]])
def test_recursive_merge_respects_minimum_and_text(sizes):
    encoding = WordEncoding()
    counter = itertools.count()
    text = "\n\n".join(" ".join(f"p{next(counter)}" for _ in range(n)) for n in sizes)
    pieces = recursive_splitter(encoding, chunk_size=100, overlap=10).split_text(text)
    merged = merge_short_chunks(text, pieces, encoding, 60)
    assert is_covered(text, merged)
    assert len(merged) == 1 or all(len(m.split()) >= 60 for m in merged)


def test_repeated_paragraphs_are_located_in_order():
    encoding = WordEncoding()
    text = "\n\n".join(["igual " * 40 + "fin"] * 6)
    pieces = recursive_splitter(encoding, chunk_size=50, overlap=0).split_text(text)
    assert "\n\n".join(merge_short_chunks(text, pieces, encoding, 70)) == text


def test_pieces_that_do_not_cover_the_text_are_rejected():
    for pieces in (["uno", "tres"], ["uno dos"], ["otro"]):
        with pytest.raises(KnowledgeBaseError):
            merge_short_chunks("uno dos tres", pieces, WordEncoding(), 1)


def test_extended_corpus_minimum_limit_and_integrity(real_encoding):
    chunks = load_corpus(CORPUS_AMPLIADO, real_encoding)
    texts = {p.name: clean_text(p.read_text(encoding="utf-8")) for d in CORPUS_AMPLIADO.dirs for p in d.iterdir()}
    assert {c.documento for c in chunks} == set(texts) and len(texts) == 26
    assert min(c.tokens for c in chunks) >= MIN_CHUNK_TOKENS
    assert len({c.id for c in chunks}) == len(chunks) == len({c.sha256 for c in chunks})
    for documento, text in texts.items():
        assert is_covered(text, [c.texto for c in chunks if c.documento == documento]), documento
    assert any(c.total > 1 for c in chunks)  # hay documentos de varios chunks: la evaluación es por chunk


def test_chunk_above_the_embedding_limit_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import rag.documents as documents

    monkeypatch.setattr(documents, "EMBEDDING_MAX_TOKENS", 50)
    (tmp_path / "a.md").write_text("# A\n\n" + words(100), encoding="utf-8")
    for load in (load_chunks, load_recursive_chunks):
        with pytest.raises(KnowledgeBaseError, match="límite del modelo de embeddings"):
            load(tmp_path, WordEncoding())


# --- Corpus del Módulo 4 -------------------------------------------------------------------------------------------


def test_original_module_4_chunks_are_byte_identical(real_encoding):
    """Los 23 ids y hashes de la Pre-entrega 4: si cambian, los resultados publicados dejan de ser reproducibles."""
    expected = json.loads((PROJECT_ROOT / "tests" / "corpus_m4_original.json").read_text(encoding="utf-8"))
    assert {c.id: c.sha256 for c in load_corpus(CORPUS_ORIGINAL, real_encoding)} == expected
    assert len(expected) == 23


def test_corpora_use_separate_namespaces():
    assert corpus_namespace(CORPUS_ORIGINAL, "runbooks") == "runbooks"
    assert corpus_namespace(CORPUS_ORIGINAL, "otro") == "otro"
    assert corpus_namespace(CORPUS_AMPLIADO, "runbooks") == "feedback-validation"
    with pytest.raises(ConfigurationError, match="reservado"):
        corpus_namespace(CORPUS_ORIGINAL, "feedback-validation")


def test_duplicate_document_names_across_folders_are_rejected(tmp_path: Path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.md").write_text("# X", encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="repetido"):
        load_corpus(Corpus("prueba", (tmp_path / "a", tmp_path / "b")), WordEncoding())


async def test_corpus_selects_the_embedding_limit(monkeypatch: pytest.MonkeyPatch):
    """El corpus original conserva el límite de 512 con el que se publicaron sus resultados; el ampliado usa 8192."""
    import rag.hybrid as hybrid

    used: list[int] = []
    monkeypatch.setenv("PINECONE_API_KEY", "fake")
    monkeypatch.setattr(hybrid, "LocalEmbeddings", lambda *, max_tokens: used.append(max_tokens))
    monkeypatch.setattr(hybrid, "load_recursive_chunks", lambda *a: [])
    monkeypatch.setattr(hybrid, "load_corpus", lambda *a: [])
    monkeypatch.setattr(hybrid, "open_index", lambda *a, **k: None)
    calls: list[dict] = []
    monkeypatch.setattr(hybrid.RAGSystem, "from_pinecone", lambda *a, **k: calls.append(k))
    for corpus in (CORPUS_ORIGINAL, CORPUS_AMPLIADO):
        hybrid.create_hybrid_rag_from_env(corpus=corpus, pinecone_client=object())
    assert used == [512, 8192]
    assert [(c["namespace"], c["min_tokens"]) for c in calls] == [("runbooks", 0), ("feedback-validation", 500)]


def test_extended_corpus_is_ingested_in_its_own_namespace_without_stale_or_duplicate_vectors(real_encoding):
    client, emb = FakePinecone(), KeywordEmbeddings(dimension=768)
    index = open_index(client, PineconeSettings(api_key=SecretStr("fake")), create=True)
    original, extended = load_corpus(CORPUS_ORIGINAL, real_encoding), load_corpus(CORPUS_AMPLIADO, real_encoding)
    ingest_pinecone(emb, index, original, namespace="runbooks")
    before = dict(index.namespaces["runbooks"])
    first = ingest_pinecone(emb, index, extended, namespace="feedback-validation", min_tokens=500)
    again = ingest_pinecone(emb, index, extended, namespace="feedback-validation", min_tokens=500)
    assert (first.nuevos, again.nuevos, again.actualizados, again.eliminados) == (28, 0, 0, 0)
    assert index.namespaces["runbooks"] == before  # el corpus publicado no se toca
    verify_corpus(index, "feedback-validation", extended, emb, min_tokens=500)
    verify_corpus(index, "runbooks", original, emb)
    assert all("chunk_min_tokens" not in meta for _, meta in before.values())
    # Un chunk que deja de existir se borra; indexar con otro chunking se rechaza.
    assert ingest_pinecone(emb, index, extended[:-1], namespace="feedback-validation", min_tokens=500).eliminados == 1
    with pytest.raises(KnowledgeBaseError, match="chunk_min_tokens"):
        verify_corpus(index, "runbooks", original, emb, min_tokens=500)


def test_ingest_cli_protects_the_reserved_namespace(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path):
    import ingestar_pinecone

    monkeypatch.setenv("PINECONE_API_KEY", "fake")
    client = FakePinecone()
    argv = ["--corpus", "ampliado", "--data-dir", str(tmp_path)]
    assert ingestar_pinecone.main(argv, client=client) == 2
    monkeypatch.setenv("PINECONE_NAMESPACE", "feedback-validation")
    assert ingestar_pinecone.main([], client=client) == 2
    assert "reservado" in capsys.readouterr().err
    assert client.calls == []  # se rechaza antes de tocar Pinecone
