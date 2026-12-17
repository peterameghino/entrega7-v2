"""Módulo 4: recuperación híbrida (semántica en Pinecone + léxica BM25) fusionada con `EnsembleRetriever`.

`RAGSystem` encapsula la búsqueda completa:

    EnsembleRetriever(
        retrievers=[PineconeRetriever(k=10), LexicalRetriever(BM25Retriever, k=10)],
        weights=[0.5, 0.5],          # Reciprocal Rank Fusion ponderada
        id_key="chunk_id",           # un chunk encontrado por las dos búsquedas aparece una sola vez
    )  -> primeros 5 resultados

- Mismo corpus e identidad: BM25 se construye con `load_recursive_chunks()`, el mismo corpus que se indexó en Pinecone,
  y `RAGSystem.from_pinecone()` verifica antes de empezar que el índice tenga exactamente esos ids y hashes.
- Procedencia: cada resultado indica si lo encontró la búsqueda semántica, la léxica o ambas. Un chunk que solo
  encontró BM25 tiene `similitud=None`: no se inventa una similitud semántica que no se midió.
- Grounding: la búsqueda semántica descarta similitudes < 0.30 y la léxica exige coincidencias reales de términos
  informativos; si no queda ningún candidato, la cadena se abstiene sin llamar al modelo. Con candidatos, la respuesta
  pasa por la misma cadena LCEL del Módulo 3 (prompt de grounding, citas verificadas, abstención).
"""

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from clients.langchain_client import build_chat_model
from config import load_config
from errors import ConfigurationError, InvalidInputError, KnowledgeBaseError

from .documents import CORPUS_ORIGINAL, DATA_DIR, Chunk, Corpus, load_corpus, load_recursive_chunks
from .pinecone_store import (
    PineconeRetriever,
    PineconeSettings,
    chunk_document,
    corpus_namespace,
    create_client,
    open_index,
    verify_corpus,
)
from .schemas import RespuestaRAG
from .store import Fragmento, LocalEmbeddings, Origen

SEMANTIC_WEIGHT = 0.5
LEXICAL_WEIGHT = 0.5
CANDIDATES_PER_RETRIEVER = 10
TOP_K = 5
MIN_LEXICAL_TERMS = 2

# Palabras vacías (español e inglés) que no aportan a la coincidencia léxica.
_STOPWORDS_TEXT = """
    a al algo algun alguna algunas alguno algunos ante antes aqui asi aun cada como con contra cual cuales cuando de del
    desde donde dos el ella ellas ellos en entre era es esa ese eso esta estan estas este esto estos fue ha hace hacer
    hay la las le les lo los mas me mi mis mucho muy ni no nos o otra otro para pero por porque puede pueden que quien
    se sea segun ser si sin sobre su sus tambien tiene tienen todo todos tu un una uno unos y ya yo debo deberia hago
    hacemos significa sucede pasa ocurre
    an and are as at be by can do does for from how i if in is it of on or should the to what when which why with
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Tokens para BM25: minúsculas, sin acentos, alfanuméricos de 2+ caracteres y sin palabras vacías.

    Conserva identificadores técnicos como `137`, `429`, `x509` o `oomkilled`, que es donde BM25 aporta.
    """
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+", plain) if len(t) >= 2 and t not in STOPWORDS]


class LexicalRetriever(BM25Retriever):
    """`BM25Retriever` (rank_bm25 Okapi) que descarta candidatos sin coincidencias reales con la pregunta.

    BM25 devuelve siempre `k` documentos, aunque ninguno comparta una palabra con la pregunta. Este filtro conserva el
    ranking de `BM25Retriever` y solo deja los chunks que contienen al menos `min_matched_terms` términos informativos
    distintos de la pregunta (o todos, si la pregunta tiene menos). Así una pregunta fuera de tema no recibe contexto
    léxico arbitrario.
    """

    min_matched_terms: int = MIN_LEXICAL_TERMS

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        terms = set(self.preprocess_func(query))
        if not terms:
            return []
        needed = min(self.min_matched_terms, len(terms))
        ranked = super()._get_relevant_documents(query, run_manager=run_manager)
        return [d for d in ranked if len(terms & set(self.preprocess_func(d.page_content))) >= needed]


class _Provenance(BaseCallbackHandler):
    """Registra qué devolvió cada búsqueda interna del ensemble (una instancia por consulta, sin estado compartido)."""

    run_inline = True

    def __init__(self) -> None:
        self.similitud: dict[str, float] = {}
        self.lexicos: set[str] = set()

    def on_retriever_end(self, documents: Sequence[Document], *, run_id: UUID, **kwargs: Any) -> None:
        for doc in documents:
            chunk_id = str(doc.metadata.get("chunk_id"))
            if "similitud" in doc.metadata:  # solo la búsqueda semántica mide similitud
                self.similitud[chunk_id] = float(doc.metadata["similitud"])
            else:
                self.lexicos.add(chunk_id)

    def origen(self, chunk_id: str) -> Origen:
        semantic, lexical = chunk_id in self.similitud, chunk_id in self.lexicos
        return "ambas" if semantic and lexical else "semantica" if semantic else "lexica"


class RAGSystem:
    """Sistema RAG híbrido: `EnsembleRetriever` (Pinecone + BM25) y, opcionalmente, la generación del Módulo 3.

    `aretrieve()` devuelve los `top_k` chunks fusionados y sin duplicados. `answer()` responde con grounding y citas
    usando la cadena LCEL del Módulo 3 sobre esos chunks (requiere un modelo de chat).
    """

    def __init__(
        self,
        semantic: BaseRetriever,
        chunks: Sequence[Chunk],
        *,
        weights: tuple[float, float] = (SEMANTIC_WEIGHT, LEXICAL_WEIGHT),
        candidates: int = CANDIDATES_PER_RETRIEVER,
        top_k: int = TOP_K,
        min_lexical_terms: int = MIN_LEXICAL_TERMS,
        model: BaseChatModel | None = None,
        max_attempts: int = 3,
        secret: str | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("El corpus no puede estar vacío")
        if not 1 <= top_k <= candidates <= 50:
            raise ValueError("Se requiere 1 <= top_k <= candidates <= 50")
        if len(weights) != 2 or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("weights debe tener dos pesos no negativos con suma positiva")
        self.top_k = top_k
        self.chunks = {c.id: c for c in chunks}
        self.semantic = semantic
        self.lexical = LexicalRetriever.from_documents(
            [chunk_document(c) for c in chunks],
            k=candidates,
            preprocess_func=tokenize,
            min_matched_terms=min_lexical_terms,
        )
        self.ensemble = EnsembleRetriever(
            retrievers=[self.semantic, self.lexical], weights=list(weights), id_key="chunk_id"
        )
        self._pipeline = None
        if model is not None:
            from .chain import RAGPipeline  # import diferido: chain no depende de este módulo

            self._pipeline = RAGPipeline(self, model, max_attempts=max_attempts, secret=secret)

    @classmethod
    def from_pinecone(
        cls,
        index: Any,
        embeddings: Embeddings,
        chunks: Sequence[Chunk],
        *,
        namespace: str,
        candidates: int = CANDIDATES_PER_RETRIEVER,
        min_similarity: float = 0.30,
        pinecone_secret: str | None = None,
        min_tokens: int = 0,
        **kwargs: Any,
    ) -> "RAGSystem":
        """Construye el sistema sobre un índice de Pinecone, después de verificar que contiene el corpus local."""
        verify_corpus(index, namespace, chunks, embeddings, pinecone_secret, min_tokens=min_tokens)
        semantic = PineconeRetriever(
            index=index,
            embeddings=embeddings,
            namespace=namespace,
            k=candidates,
            min_similarity=min_similarity,
            secret=pinecone_secret,
        )
        return cls(semantic, chunks, candidates=candidates, **kwargs)

    async def aretrieve(self, pregunta: str) -> list[Fragmento]:
        """Top-k híbrido: búsqueda semántica y léxica (10 candidatos cada una), fusión RRF ponderada, sin duplicados."""
        provenance = _Provenance()
        documents = await self.ensemble.ainvoke(pregunta, config={"callbacks": [provenance]})
        fragmentos = []
        for doc in documents[: self.top_k]:
            chunk = self.chunks.get(str(doc.metadata.get("chunk_id")))
            if chunk is None:  # el índice cambió después de verificarlo: no se mezclan corpus
                raise KnowledgeBaseError(
                    "Pinecone devolvió un chunk que no está en data/: ejecutar ingestar_pinecone.py"
                )
            fragmentos.append(
                Fragmento(
                    id=chunk.id,
                    documento=chunk.documento,
                    fragmento=chunk.indice,
                    texto=chunk.texto,
                    similitud=provenance.similitud.get(chunk.id),
                    origen=provenance.origen(chunk.id),
                )
            )
        return fragmentos

    async def answer(self, pregunta: str) -> RespuestaRAG:
        """Respuesta validada con citas sobre los chunks híbridos, o abstención (misma cadena que el Módulo 3)."""
        if self._pipeline is None:
            raise ConfigurationError("RAGSystem se creó sin modelo de chat: no puede generar respuestas")
        if not isinstance(pregunta, str):
            raise InvalidInputError("La pregunta debe ser texto")
        return await self._pipeline.answer(pregunta)


def create_hybrid_rag_from_env(
    *,
    with_model: bool = False,
    provider: str | None = None,
    model: str | None = None,
    embeddings: Embeddings | None = None,
    data_dir: Path = DATA_DIR,
    corpus: Corpus = CORPUS_ORIGINAL,
    pinecone_client: Any = None,
) -> RAGSystem:
    """`RAGSystem` con la configuración del `.env`: índice de Pinecone existente (no lo crea) y corpus de `data/`.

    `with_model=True` agrega el modelo de chat de `LLM_PROVIDER`/`LLM_MODEL` para `answer()`; sin él solo recupera
    (así `evaluate.py` no necesita ni usa una API key de LLM). `corpus` elige qué documentos y qué namespace se usan.
    """
    settings = PineconeSettings.from_env()
    pinecone_secret = settings.api_key.get_secret_value()
    llm: dict[str, Any] = {}
    if with_model:
        config = load_config(provider, model)
        llm = {"model": build_chat_model(config), "secret": config.api_key.get_secret_value()}
    namespace = corpus_namespace(corpus, settings.namespace)
    chunks = load_recursive_chunks(data_dir) if corpus == CORPUS_ORIGINAL else load_corpus(corpus)
    index = open_index(pinecone_client or create_client(settings), settings, create=False)
    return RAGSystem.from_pinecone(
        index,
        embeddings or LocalEmbeddings(max_tokens=corpus.embedding_tokens),
        chunks,
        namespace=namespace,
        min_tokens=corpus.min_tokens,
        pinecone_secret=pinecone_secret,
        **llm,
    )
