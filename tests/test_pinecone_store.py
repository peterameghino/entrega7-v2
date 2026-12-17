"""Módulo 4, infraestructura e ingesta: configuración, índice condicional, compatibilidad, upsert por lotes,
metadata, idempotencia, errores del SDK y búsqueda semántica. Con un doble en memoria del SDK de Pinecone v10."""

import pytest
from langchain_core.retrievers import BaseRetriever
from pinecone.errors.exceptions import ServiceError, UnauthorizedError
from pydantic import SecretStr

from errors import ConfigurationError, KnowledgeBaseError
from rag.documents import DATA_DIR, RECURSIVE_CHUNK_SIZE, load_recursive_chunks
from rag.pinecone_store import (
    DEFAULT_NAMESPACE,
    PineconeRetriever,
    PineconeSettings,
    ensure_index,
    ingest_pinecone,
    open_index,
    verify_corpus,
)

from .pinecone_fakes import FakePinecone
from .rag_fakes import KeywordEmbeddings, WordEncoding

SECRET = "pinecone-test-value-not-real"


def settings(**overrides) -> PineconeSettings:
    return PineconeSettings(api_key=SecretStr(SECRET), **overrides)


def corpus(chunk_size: int = 120, overlap: int = 20):
    return load_recursive_chunks(DATA_DIR, WordEncoding(), chunk_size=chunk_size, overlap=overlap)


def embeddings() -> KeywordEmbeddings:
    return KeywordEmbeddings(dimension=768)


@pytest.fixture
def index():
    return open_index(FakePinecone(), settings(), create=True)


# --- Configuración -------------------------------------------------------------------------------------------------


def test_settings_require_api_key():
    with pytest.raises(ConfigurationError, match="PINECONE_API_KEY"):
        PineconeSettings.from_env()


def test_settings_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PINECONE_API_KEY", SECRET)
    s = PineconeSettings.from_env()
    assert (s.index_name, s.cloud, s.region, s.namespace) == ("devops-runbooks", "aws", "us-east-1", "runbooks")
    assert SECRET not in repr(s)  # SecretStr: la clave no aparece al imprimir la configuración
    monkeypatch.setenv("PINECONE_INDEX_NAME", "otro-indice")
    monkeypatch.setenv("PINECONE_REGION", "EU-WEST-1")
    monkeypatch.setenv("PINECONE_NAMESPACE", "pruebas")
    s = PineconeSettings.from_env()
    assert (s.index_name, s.region, s.namespace) == ("otro-indice", "eu-west-1", "pruebas")


@pytest.mark.parametrize(("var", "value"), [("PINECONE_INDEX_NAME", "Mi_Indice"), ("PINECONE_CLOUD", "ibm")])
def test_settings_reject_invalid_values(monkeypatch: pytest.MonkeyPatch, var: str, value: str):
    monkeypatch.setenv("PINECONE_API_KEY", SECRET)
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigurationError, match=var):
        PineconeSettings.from_env()


# --- Índice condicional y compatibilidad ---------------------------------------------------------------------------


def test_index_is_created_only_when_missing_with_serverless_768_cosine():
    client = FakePinecone()
    _, created = ensure_index(client, settings(region="us-west-2"))
    assert created
    creates = [detail for name, detail in client.calls if name == "create"]
    assert creates == [
        {
            "name": "devops-runbooks",
            "field": "_values",
            "type": "dense_vector",
            "dimension": 768,
            "metric": "cosine",
            "deployment_type": "managed",
            "cloud": "aws",
            "region": "us-west-2",
        }
    ]
    _, created_again = ensure_index(client, settings(region="us-west-2"))
    assert not created_again
    assert sum(1 for name, _ in client.calls if name == "create") == 1


def test_existing_document_index_is_rejected():
    client = FakePinecone()
    client.add_index("devops-runbooks", field="body")  # índice de documentos: no lo atiende upsert/query
    with pytest.raises(KnowledgeBaseError, match="_values"):
        ensure_index(client, settings())
    assert [name for name, _ in client.calls] == ["exists", "describe"]


def test_index_name_falls_back_to_index_name_variable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PINECONE_API_KEY", SECRET)
    monkeypatch.setenv("INDEX_NAME", "ai-engineering-m4")
    assert PineconeSettings.from_env().index_name == "ai-engineering-m4"
    monkeypatch.setenv("PINECONE_INDEX_NAME", "prioritario")
    assert PineconeSettings.from_env().index_name == "prioritario"


def test_missing_index_is_not_created_when_create_is_false():
    client = FakePinecone()
    with pytest.raises(KnowledgeBaseError, match=r"ingestar_pinecone\.py"):
        ensure_index(client, settings(), create=False)
    assert not [c for c in client.calls if c[0] == "create"]


@pytest.mark.parametrize(
    ("dimension", "metric", "ready", "message"),
    [
        (1536, "cosine", True, "dimensión 1536"),
        (768, "dotproduct", True, "métrica dotproduct"),
        (768, "cosine", False, "no está listo"),
    ],
)
def test_existing_incompatible_index_is_rejected_and_never_modified(dimension, metric, ready, message):
    client = FakePinecone()
    client.add_index("devops-runbooks", dimension=dimension, metric=metric, ready=ready)
    with pytest.raises(KnowledgeBaseError, match=message):
        ensure_index(client, settings())
    assert [name for name, _ in client.calls] == ["exists", "describe"]  # ni create ni delete


# --- Ingesta -------------------------------------------------------------------------------------------------------


def test_ingest_upserts_in_batches_with_complete_metadata(index):
    chunks = corpus()
    report = ingest_pinecone(embeddings(), index, chunks, batch_size=7)
    sizes = [n for name, n in index.calls if name == "upsert"]
    assert sum(sizes) == len(chunks) and max(sizes) == 7 and len(sizes) == -(-len(chunks) // 7)
    assert (report.nuevos, report.actualizados, report.sin_cambios, report.eliminados) == (len(chunks), 0, 0, 0)
    stored = index.namespaces[DEFAULT_NAMESPACE]
    assert set(stored) == {c.id for c in chunks}
    first = chunks[0]
    _, meta = stored[first.id]
    assert meta["chunk_id"] == first.id and meta["texto"] == first.texto
    assert meta["documento"] == first.documento and meta["categoria"] == first.categoria != "general"
    assert meta["fragmento"] == first.indice and meta["sha256"] == first.sha256
    assert meta["embedding_model"] == "fake-keyword-embeddings" and meta["chunk_size"] == RECURSIVE_CHUNK_SIZE
    assert "pagina" not in meta  # corpus Markdown/texto: no hay páginas


def test_repeated_ingest_writes_nothing_and_has_no_duplicates(index):
    chunks = corpus()
    ingest_pinecone(embeddings(), index, chunks)
    writes = len([c for c in index.calls if c[0] in ("upsert", "delete")])
    report = ingest_pinecone(embeddings(), index, chunks)
    assert len([c for c in index.calls if c[0] in ("upsert", "delete")]) == writes
    assert (report.nuevos, report.actualizados, report.sin_cambios) == (0, 0, len(chunks))
    assert len(index.namespaces[DEFAULT_NAMESPACE]) == len(chunks)


def test_ingest_updates_changed_chunks_and_deletes_stale_ones(index):
    chunks = corpus()
    ingest_pinecone(embeddings(), index, chunks)
    changed = chunks[1].__class__(**{**chunks[1].__dict__, "texto": chunks[1].texto + " Cambio."})
    dropped = [c for c in chunks if c.documento != chunks[-1].documento]
    current = [changed if c.id == changed.id else c for c in dropped]
    report = ingest_pinecone(embeddings(), index, current)
    removed = len(chunks) - len(dropped)
    assert (report.nuevos, report.actualizados, report.eliminados) == (0, 1, removed)
    assert set(index.namespaces[DEFAULT_NAMESPACE]) == {c.id for c in current}
    assert index.namespaces[DEFAULT_NAMESPACE][changed.id][1]["texto"].endswith("Cambio.")


def test_ingest_rejects_vectors_built_with_another_configuration(index):
    chunks = corpus()
    ingest_pinecone(embeddings(), index, chunks)
    with pytest.raises(KnowledgeBaseError, match="--reconstruir"):
        ingest_pinecone(KeywordEmbeddings(dimension=768, model_name="otro-modelo"), index, chunks)


def test_rebuild_deletes_the_namespace_and_reindexes(index):
    chunks = corpus()
    ingest_pinecone(embeddings(), index, chunks)
    report = ingest_pinecone(KeywordEmbeddings(dimension=768, model_name="otro-modelo"), index, chunks, rebuild=True)
    assert ("delete", "all") in index.calls
    assert report.nuevos == len(chunks)


def test_rebuild_reuploads_everything_even_if_the_delete_is_not_visible_yet(index, monkeypatch):
    chunks = corpus()
    ingest_pinecone(embeddings(), index, chunks)
    snapshot = {k: dict(v) for k, v in index.namespaces.items()}
    original_delete = index.delete

    def lagging_delete(**kwargs):  # consistencia eventual: el borrado todavía no se ve en list/fetch
        original_delete(**kwargs)
        index.namespaces.update({k: dict(v) for k, v in snapshot.items()})

    monkeypatch.setattr(index, "delete", lagging_delete)
    report = ingest_pinecone(embeddings(), index, chunks, rebuild=True)
    assert report.nuevos == len(chunks) and report.sin_cambios == 0
    assert sum(n for name, n in index.calls if name == "upsert") == 2 * len(chunks)


def test_sdk_errors_become_knowledge_base_errors_without_the_key(index):
    index.fail_with = UnauthorizedError()
    with pytest.raises(KnowledgeBaseError, match="PINECONE_API_KEY") as auth:
        ingest_pinecone(embeddings(), index, corpus(), secret=SECRET)
    index.fail_with = ServiceError(f"upstream failed for key {SECRET}", status_code=503)
    with pytest.raises(KnowledgeBaseError, match="ServiceError") as service:
        ingest_pinecone(embeddings(), index, corpus(), secret=SECRET)
    for error in (auth.value, service.value):
        assert SECRET not in str(error)
        assert error.__cause__ is None and error.__suppress_context__


# --- Corpus y búsqueda semántica -----------------------------------------------------------------------------------


def test_verify_corpus_detects_empty_and_diverging_indexes(index):
    chunks = corpus()
    with pytest.raises(KnowledgeBaseError, match="vacío"):
        verify_corpus(index, DEFAULT_NAMESPACE, chunks, embeddings())
    ingest_pinecone(embeddings(), index, chunks)
    verify_corpus(index, DEFAULT_NAMESPACE, chunks, embeddings())  # coincide: no lanza
    with pytest.raises(KnowledgeBaseError, match="faltan 0, sobran 1"):
        verify_corpus(index, DEFAULT_NAMESPACE, chunks[1:], embeddings())


async def test_pinecone_retriever_returns_documents_with_similarity_above_threshold(index):
    chunks = corpus()
    ingest_pinecone(embeddings(), index, chunks)
    retriever = PineconeRetriever(index=index, embeddings=embeddings(), k=10, min_similarity=0.2)
    assert isinstance(retriever, BaseRetriever)
    docs = await retriever.ainvoke("throttling HTTP 429 Retry-After backoff Azure")
    assert docs and docs[0].metadata["documento"] == "azure-api-throttling.md"
    assert all(d.metadata["similitud"] >= 0.2 for d in docs) and len(docs) <= 10
    assert ("query", 10) in index.calls
    exact = chunks[5].texto  # el mismo texto: similitud 1.0; con un umbral mayor que cualquier otra, solo queda ese
    strict = PineconeRetriever(index=index, embeddings=embeddings(), k=10, min_similarity=0.999)
    assert [d.metadata["chunk_id"] for d in await strict.ainvoke(exact)] == [chunks[5].id]
    assert await strict.ainvoke("throttling HTTP 429 Retry-After backoff Azure") == []
