"""Módulo 4, recuperación híbrida: RecursiveCharacterTextSplitter, RAGSystem (EnsembleRetriever + BM25Retriever),
fusión sin duplicados, procedencia, candidatos solo léxicos, grounding/abstención y CLIs. Sin red ni claves."""

from typing import Any

import pytest
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

import consultar_hibrido
import ingestar_pinecone
from errors import ConfigurationError, KnowledgeBaseError, StructuredOutputError
from rag import MENSAJE_ABSTENCION, RAGPipeline
from rag.documents import DATA_DIR, extract_category, load_recursive_chunks, recursive_splitter
from rag.hybrid import LexicalRetriever, RAGSystem, tokenize
from rag.pinecone_store import PineconeRetriever, PineconeSettings, ingest_pinecone, open_index

from .conftest import FAKE_KEY
from .pinecone_fakes import FakePinecone
from .rag_fakes import KeywordEmbeddings, WordEncoding
from .test_extraction import ScriptedChatModel
from .test_rag_chain import answer_msg


def corpus():
    return load_recursive_chunks(DATA_DIR, WordEncoding(), chunk_size=120, overlap=20)


ACR = next(c.id for c in corpus() if "AcrPull" in c.texto)  # primer chunk que menciona el rol AcrPull


@pytest.fixture(scope="module")
def chunks():
    return corpus()


@pytest.fixture
def pinecone_system(chunks):
    index = open_index(FakePinecone(), PineconeSettings(api_key=SecretStr("fake")), create=True)
    emb = KeywordEmbeddings(dimension=768)
    ingest_pinecone(emb, index, chunks)
    return RAGSystem.from_pinecone(index, emb, chunks, namespace="runbooks")


class StubSemantic(BaseRetriever):
    """Búsqueda semántica guionada: devuelve los ids dados con su similitud, en ese orden."""

    hits: list[tuple[str, float]]
    texts: dict[str, str]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=self.texts[i], metadata={"chunk_id": i, "similitud": s}) for i, s in self.hits]


def stub_system(chunks, hits, **kwargs: Any) -> RAGSystem:
    return RAGSystem(StubSemantic(hits=hits, texts={c.id: c.texto for c in chunks}), chunks, **kwargs)


# --- Chunking recursivo --------------------------------------------------------------------------------------------


def test_recursive_splitter_is_langchain_recursive_character_splitter_measured_in_tokens():
    splitter = recursive_splitter(WordEncoding(), chunk_size=10, overlap=3)
    assert isinstance(splitter, RecursiveCharacterTextSplitter)
    parts = splitter.split_text(" ".join(f"palabra{i}" for i in range(40)))
    assert len(parts) > 3 and all(len(p.split()) <= 10 for p in parts)
    assert parts[0].split()[-3:] == parts[1].split()[:3]  # solapamiento de 3 tokens


def test_recursive_chunks_keep_source_category_and_stable_ids(chunks):
    assert chunks == corpus()  # determinista: mismos ids y textos en cada ejecución
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.documento for c in chunks} == {p.name for p in DATA_DIR.iterdir() if p.suffix in (".md", ".txt")}
    assert all(c.tokens <= 120 and c.texto for c in chunks)
    assert {c.categoria for c in chunks} >= {"kubernetes", "seguridad", "azure", "procesos"}
    assert "general" not in {c.categoria for c in chunks}


def test_extract_category():
    assert extract_category("# T\n\nCategoría: Kubernetes\n\ntexto") == "kubernetes"
    assert extract_category("# T\n\ncategoria: redes") == "redes"
    assert extract_category("# Sin categoría declarada") == "general"


def test_tokenize_keeps_technical_identifiers_and_drops_stopwords():
    assert tokenize("¿Qué significa el exit code 137 y el error x509 en la réplica?") == [
        "exit",
        "code",
        "137",
        "error",
        "x509",
        "replica",
    ]


# --- RAGSystem: estructura -----------------------------------------------------------------------------------------


def test_rag_system_encapsulates_a_real_ensemble_of_pinecone_and_bm25(pinecone_system):
    ensemble = pinecone_system.ensemble
    assert isinstance(ensemble, EnsembleRetriever)
    semantic, lexical = ensemble.retrievers
    assert isinstance(semantic, PineconeRetriever) and isinstance(lexical, BM25Retriever)
    assert isinstance(lexical, LexicalRetriever)
    assert ensemble.weights == [0.5, 0.5] and ensemble.id_key == "chunk_id"
    assert semantic.k == lexical.k == 10 and pinecone_system.top_k == 5
    assert {d.metadata["chunk_id"] for d in lexical.docs} == set(pinecone_system.chunks)  # mismo corpus e ids


def test_from_pinecone_rejects_an_index_that_does_not_match_the_local_corpus(chunks):
    index = open_index(FakePinecone(), PineconeSettings(api_key=SecretStr("fake")), create=True)
    emb = KeywordEmbeddings(dimension=768)
    ingest_pinecone(emb, index, chunks[:-1])
    with pytest.raises(KnowledgeBaseError, match="no coincide con data/"):
        RAGSystem.from_pinecone(index, emb, chunks, namespace="runbooks")


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": 11, "candidates": 10}, {"weights": (-1.0, 1.0)}])
def test_rag_system_validates_parameters(chunks, kwargs):
    with pytest.raises(ValueError):
        stub_system(chunks, [], **kwargs)


# --- Fusión, duplicados y procedencia ------------------------------------------------------------------------------


async def test_fusion_deduplicates_and_reports_provenance_without_fabricating_similarity(chunks):
    texts = {c.id: c.texto for c in chunks}
    acr = [i for i, t in texts.items() if "AcrPull" in t]
    other = [i for i in texts if i.startswith("postgres")][:2]
    # La búsqueda semántica devuelve el primer chunk de ACR y dos ajenos; la léxica encuentra los de ACR por "AcrPull".
    system = stub_system(chunks, [(acr[0], 0.81), (other[0], 0.62), (other[1], 0.55)])
    result = await system.aretrieve("rol AcrPull de la identidad del kubelet")
    ids = [f.id for f in result]
    assert len(ids) == len(set(ids)) <= 5
    by_id = {f.id: f for f in result}
    assert by_id[acr[0]].origen == "ambas" and by_id[acr[0]].similitud == 0.81
    assert ids[0] == acr[0]  # está en las dos listas: la fusión RRF lo pone primero
    assert by_id[other[0]].origen == "semantica" and by_id[other[0]].similitud == 0.62
    lexical_only = [f for f in result if f.origen == "lexica"]
    assert lexical_only and all(f.similitud is None for f in lexical_only)
    assert all(f.texto == texts[f.id] for f in result)


async def test_hybrid_surfaces_lexical_only_candidates_that_semantic_search_misses(pinecone_system):
    semantic = await pinecone_system.semantic.ainvoke("AcrPull")
    assert ACR not in {d.metadata["chunk_id"] for d in semantic}  # el embedding no lo encuentra
    result = await pinecone_system.aretrieve("AcrPull")
    hit = next(f for f in result if f.id == ACR)
    assert hit.origen == "lexica" and hit.similitud is None


async def test_lexical_retriever_requires_real_term_matches(chunks):
    system = stub_system(chunks, [])
    assert await system.lexical.ainvoke("receta de paella valenciana con azafrán") == []
    assert await system.lexical.ainvoke("¿qué es esto?") == []  # solo palabras vacías
    docs = await system.lexical.ainvoke("terraform force-unlock lease")
    assert docs and docs[0].metadata["documento"] == "terraform-state-lock.md"


# --- Grounding y abstención ----------------------------------------------------------------------------------------


async def test_off_topic_question_abstains_without_calling_the_model(pinecone_system):
    model = ScriptedChatModel(script=[AssertionError("no debía llamarse al modelo")])
    pipeline = RAGPipeline(pinecone_system, model, wait_max_s=0)
    result = await pipeline.answer("¿Cómo configuro la replicación de Apache Kafka entre dos regiones?")
    assert result.respuesta == MENSAJE_ABSTENCION and not result.evidencia_suficiente and model.calls == 0


async def test_answer_can_cite_a_lexical_only_chunk_and_keeps_its_missing_similarity(chunks):
    grounded = {
        "respuesta": "Asignar el rol AcrPull a la identidad del kubelet.",
        "evidencia_suficiente": True,
        "fuentes": [ACR],
        "aspectos_sin_respaldo": [],
    }
    model = ScriptedChatModel(script=[answer_msg(grounded)])
    system = stub_system(chunks, [], model=model, secret=FAKE_KEY)
    result = await system.answer("¿Qué rol necesita la identidad del kubelet? AcrPull")
    assert [f.id for f in result.fuentes] == [ACR]
    assert result.fuentes[0].similitud is None and result.fuentes[0].origen == "lexica"
    assert f'<fragmento id="{ACR}"' in model.prompts[0][1].content


async def test_citation_outside_the_hybrid_results_is_rejected(chunks):
    invented = {
        "respuesta": "x",
        "evidencia_suficiente": True,
        "fuentes": ["inventado.md#0"],
        "aspectos_sin_respaldo": [],
    }
    model = ScriptedChatModel(script=[answer_msg(invented)])
    pipeline = RAGPipeline(stub_system(chunks, []), model, max_attempts=2, wait_max_s=0)
    with pytest.raises(StructuredOutputError):
        await pipeline.answer("AcrPull kubelet")
    assert model.calls == 2


async def test_answer_without_model_is_a_configuration_error(chunks):
    with pytest.raises(ConfigurationError):
        await stub_system(chunks, []).answer("AcrPull")


# --- CLIs ----------------------------------------------------------------------------------------------------------


def test_ingestion_cli_creates_index_then_is_idempotent(monkeypatch, capsys, chunks):
    monkeypatch.setenv("PINECONE_API_KEY", "pc-test-key-zz")
    monkeypatch.setattr(ingestar_pinecone, "load_recursive_chunks", lambda *a, **k: chunks)
    client, emb = FakePinecone(), KeywordEmbeddings(dimension=768)
    assert ingestar_pinecone.main([], embeddings=emb, client=client) == 0
    first = capsys.readouterr().out
    assert "Índice creado." in first and f"nuevos {len(chunks)}" in first
    assert ingestar_pinecone.main([], embeddings=emb, client=client) == 0
    second = capsys.readouterr().out
    assert "ya existía y es compatible" in second and "nuevos 0, actualizados 0" in second
    assert "pc-test-key-zz" not in first + second


def test_ingestion_cli_index_only_and_error_exit_codes(monkeypatch, capsys):
    assert ingestar_pinecone.main(["--solo-indice"], client=FakePinecone()) == 2  # sin PINECONE_API_KEY
    assert "PINECONE_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("PINECONE_API_KEY", "pc-test-key-zz")
    client = FakePinecone()
    assert ingestar_pinecone.main(["--solo-indice"], client=client) == 0
    assert not client.data["devops-runbooks"].calls  # no subió vectores
    bad = FakePinecone()
    bad.add_index("devops-runbooks", dimension=384)
    assert ingestar_pinecone.main(["--solo-indice"], client=bad) == 2
    assert "dimensión 384" in capsys.readouterr().err


async def test_query_cli_prints_provenance(pinecone_system, capsys):
    assert await consultar_hibrido.run(consultar_hibrido.parse_args(["AcrPull"]), pinecone_system) == 0
    out = capsys.readouterr().out
    assert f"{ACR} | origen: lexica | similitud: n/d (solo BM25)" in out
    assert await consultar_hibrido.run(consultar_hibrido.parse_args(["receta de paella"]), pinecone_system) == 0
    assert "se abstendría" in capsys.readouterr().out
