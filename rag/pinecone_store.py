"""Módulo 4: índice vectorial en Pinecone Serverless (SDK nativo `pinecone`) y búsqueda semántica sobre él.

- Configuración: `PineconeSettings.from_env()` lee `PINECONE_API_KEY` (obligatoria, se guarda como `SecretStr`),
  `PINECONE_INDEX_NAME` (o `INDEX_NAME`), `PINECONE_CLOUD`, `PINECONE_REGION` y `PINECONE_NAMESPACE` del entorno
  (`.env` incluido).
- Índice: `ensure_index()` lo crea solo si no existe y, si ya existe, valida que sea compatible antes de usarlo. Con el
  SDK v10 se declara el esquema actual `{"fields": {"_values": dense_vector 768, coseno}}`: `_values` es el nombre
  reservado del campo denso que atiende la API de vectores (`upsert`/`query`), el mismo índice que crea la forma
  heredada `dimension=`/`metric=` pero sin parámetros obsoletos. Despliegue serverless (`managed`).
- Vectores: id `<archivo>#<n>` (el mismo que usa BM25) y metadata con el texto original del chunk, el documento de
  origen, la categoría, la posición, el hash SHA-256 y la configuración de embeddings/chunking.
- Ingesta idempotente: compara los hashes guardados con los del corpus local, sube por lotes solo lo nuevo o cambiado y
  borra los ids que ya no existen. Repetirla sin cambios no escribe nada.
- Errores: toda excepción del SDK se traduce a `KnowledgeBaseError` con un mensaje sin la API key.
"""

import asyncio
import contextlib
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, SecretStr

from errors import ConfigurationError, KnowledgeBaseError, redact

from .documents import (
    CORPORA,
    EMBEDDING_MAX_TOKENS,
    RECURSIVE_CHUNK_OVERLAP,
    RECURSIVE_CHUNK_SIZE,
    TOKENIZER_NAME,
    Chunk,
    Corpus,
)
from .store import IngestReport, model_name_of

EMBEDDING_DIMENSION = 768  # jinaai/jina-embeddings-v2-base-es
METRIC = "cosine"
# Nombre reservado del campo denso que usa la API de vectores del SDK v10 (upsert/query/fetch/list).
DENSE_FIELD = "_values"
SPARSE_FIELD = "_sparse_values"  # campo implícito que Pinecone agrega al describir un índice de vectores densos
DEFAULT_INDEX_NAME = "devops-runbooks"
DEFAULT_CLOUD = "aws"
DEFAULT_REGION = "us-east-1"
DEFAULT_NAMESPACE = "runbooks"
UPSERT_BATCH_SIZE = 100
FETCH_BATCH_SIZE = 100
INDEX_READY_TIMEOUT_S = 300

_INDEX_NAME = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$")


# --- Configuración -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PineconeSettings:
    api_key: SecretStr
    index_name: str = DEFAULT_INDEX_NAME
    cloud: str = DEFAULT_CLOUD
    region: str = DEFAULT_REGION
    namespace: str = DEFAULT_NAMESPACE

    @classmethod
    def from_env(cls) -> "PineconeSettings":
        """Lee la configuración de Pinecone del entorno (y del `.env`). Falla con `ConfigurationError` si falta algo."""
        load_dotenv()
        api_key = os.environ.get("PINECONE_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError("Falta PINECONE_API_KEY: completarla en .env (ver .env.example)")
        settings = cls(
            api_key=SecretStr(api_key),
            index_name=(
                os.environ.get("PINECONE_INDEX_NAME", "").strip()
                or os.environ.get("INDEX_NAME", "").strip()
                or DEFAULT_INDEX_NAME
            ),
            cloud=os.environ.get("PINECONE_CLOUD", "").strip().lower() or DEFAULT_CLOUD,
            region=os.environ.get("PINECONE_REGION", "").strip().lower() or DEFAULT_REGION,
            namespace=os.environ.get("PINECONE_NAMESPACE", "").strip() or DEFAULT_NAMESPACE,
        )
        if not _INDEX_NAME.match(settings.index_name):
            raise ConfigurationError(
                "PINECONE_INDEX_NAME debe tener de 1 a 45 caracteres: minúsculas, números y guiones "
                f"(recibido: {settings.index_name!r})"
            )
        if settings.cloud not in {"aws", "gcp", "azure"}:
            raise ConfigurationError(f"PINECONE_CLOUD debe ser aws, gcp o azure (recibido: {settings.cloud!r})")
        return settings


def create_client(settings: PineconeSettings) -> Any:
    """Cliente del SDK nativo de Pinecone (sin llamadas de red hasta la primera operación)."""
    from pinecone import Pinecone

    return Pinecone(api_key=settings.api_key.get_secret_value(), source_tag="coderhouse-devops-rag")


@contextlib.contextmanager
def pinecone_errors(action: str, secret: str | None = None) -> Iterator[None]:
    """Traduce cualquier error del SDK de Pinecone a `KnowledgeBaseError`, sin la API key en el mensaje."""
    try:
        yield
    except KnowledgeBaseError:
        raise
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            detail = "Pinecone rechazó la API key (revisar PINECONE_API_KEY)"
        else:
            detail = redact(str(exc).splitlines()[0][:300] if str(exc) else "", secret) or "sin detalle"
        raise KnowledgeBaseError(f"Error de Pinecone al {action} ({type(exc).__name__}): {detail}") from None


# --- Índice --------------------------------------------------------------------------------------------------------


def index_schema(dimension: int = EMBEDDING_DIMENSION) -> dict[str, Any]:
    """Esquema v10 de un índice de vectores densos que atiende la API de vectores (`upsert`/`query`)."""
    return {"fields": {DENSE_FIELD: {"type": "dense_vector", "dimension": dimension, "metric": METRIC}}}


def check_index_compatible(model: Any, dimension: int = EMBEDDING_DIMENSION) -> None:
    """Rechaza un índice existente que no sirve para estos embeddings, en lugar de mezclar espacios vectoriales.

    Debe tener el campo denso `_values` (índice de vectores, no un índice de documentos con embedding integrado) con
    la dimensión y la métrica de los embeddings locales, y estar listo. Pinecone describe todo índice de vectores
    densos con un campo implícito `_sparse_values` (valores dispersos opcionales por vector): se acepta; cualquier otro
    campo indica un índice de documentos y se rechaza.
    """
    fields = getattr(getattr(model, "schema", None), "fields", None) or {}
    name = getattr(model, "name", "?")
    field = fields.get(DENSE_FIELD)
    extra = sorted(set(fields) - {DENSE_FIELD, SPARSE_FIELD})
    if field is None or getattr(field, "dimension", None) is None or extra:
        raise KnowledgeBaseError(
            f"El índice de Pinecone '{name}' no es un índice de vectores densos con el campo '{DENSE_FIELD}' "
            f"(campos: {sorted(fields)}). Usar otro PINECONE_INDEX_NAME o crear el índice con este proyecto."
        )
    problems = []
    if int(field.dimension) != dimension:
        problems.append(f"dimensión {field.dimension} (se esperaba {dimension})")
    if str(field.metric).lower() != METRIC:
        problems.append(f"métrica {field.metric} (se esperaba {METRIC})")
    if problems:
        raise KnowledgeBaseError(
            f"El índice de Pinecone '{name}' es incompatible con los embeddings locales: " + ", ".join(problems) + ". "
            "Usar otro PINECONE_INDEX_NAME; este proyecto nunca borra ni modifica un índice existente."
        )
    status = getattr(model, "status", None)
    if not getattr(status, "ready", False) or not getattr(model, "host", None):
        raise KnowledgeBaseError(f"El índice de Pinecone '{name}' todavía no está listo. Reintentar en unos minutos.")


def ensure_index(
    client: Any, settings: PineconeSettings, *, dimension: int = EMBEDDING_DIMENSION, create: bool = True
) -> tuple[Any, bool]:
    """Devuelve (descripción del índice, si se creó ahora). Lo crea solo si no existe y `create` es True."""
    secret = settings.api_key.get_secret_value()
    with pinecone_errors("consultar el índice", secret):
        exists = bool(client.indexes.exists(settings.index_name))
    created = False
    if not exists:
        if not create:
            raise KnowledgeBaseError(
                f"No existe el índice de Pinecone '{settings.index_name}'. Crearlo e indexar con: "
                "python ingestar_pinecone.py"
            )
        with pinecone_errors("crear el índice", secret):
            client.indexes.create(
                name=settings.index_name,
                schema=index_schema(dimension),
                deployment={"deployment_type": "managed", "cloud": settings.cloud, "region": settings.region},
                timeout=INDEX_READY_TIMEOUT_S,
            )
        created = True
    with pinecone_errors("describir el índice", secret):
        model = client.indexes.describe(settings.index_name)
    check_index_compatible(model, dimension)
    return model, created


def open_index(client: Any, settings: PineconeSettings, *, dimension: int = EMBEDDING_DIMENSION, create: bool) -> Any:
    """Cliente del plano de datos del índice (validado), listo para upsert/query/fetch."""
    model, _ = ensure_index(client, settings, dimension=dimension, create=create)
    with pinecone_errors("abrir el índice", settings.api_key.get_secret_value()):
        return client.index(host=model.host)


# --- Metadata y corpus ---------------------------------------------------------------------------------------------


def corpus_namespace(corpus: Corpus, configured: str) -> str:
    """Namespace de un corpus: el reservado, si tiene, o el configurado.

    Un corpus sin namespace reservado no puede usar el de otro: la ingesta sincroniza (borra los ids que sobran) y
    reemplazaría sus vectores.
    """
    if corpus.namespace:
        return corpus.namespace
    if configured in {c.namespace for c in CORPORA.values()}:
        raise ConfigurationError(
            f"El namespace '{configured}' está reservado para otro corpus: usar otro PINECONE_NAMESPACE"
        )
    return configured


def index_config(embeddings: Embeddings, min_tokens: int = 0) -> dict[str, str | int]:
    """Configuración que cada vector guarda para detectar un índice armado con otro modelo o chunking.

    El mínimo y el límite de tokens solo se guardan cuando hay mínimo: los vectores del corpus original no los tienen.
    """
    config: dict[str, str | int] = {
        "embedding_model": model_name_of(embeddings),
        "tokenizer": TOKENIZER_NAME,
        "chunk_size": RECURSIVE_CHUNK_SIZE,
        "chunk_overlap": RECURSIVE_CHUNK_OVERLAP,
    }
    if min_tokens:
        config["chunk_min_tokens"] = min_tokens
        config["embedding_max_tokens"] = getattr(embeddings, "max_tokens", EMBEDDING_MAX_TOKENS)
    return config


def chunk_metadata(chunk: Chunk, config: dict[str, str | int]) -> dict[str, str | int]:
    """Metadata de un vector. No hay campo de página: el corpus es Markdown/texto, sin páginas."""
    return {
        "chunk_id": chunk.id,
        "texto": chunk.texto,
        "documento": chunk.documento,
        "titulo": chunk.titulo,
        "categoria": chunk.categoria,
        "fragmento": chunk.indice,
        "total_fragmentos": chunk.total,
        "tokens": chunk.tokens,
        "sha256": chunk.sha256,
        **config,
    }


def _batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def list_ids(index: Any, namespace: str) -> list[str]:
    ids: list[str] = []
    for page in index.list(namespace=namespace):
        ids += [item.id for item in page.vectors]
    return ids


def fetch_metadata(index: Any, namespace: str, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for batch in _batches(list(ids), FETCH_BATCH_SIZE):
        response = index.fetch(ids=list(batch), namespace=namespace)
        found.update({vid: dict(vector.metadata or {}) for vid, vector in response.vectors.items()})
    return found


def _config_mismatch(stored: dict[str, dict[str, Any]], config: dict[str, str | int]) -> list[str]:
    seen = {(k, meta.get(k)) for meta in stored.values() for k in config}
    return sorted(f"{k}: índice={v!r}, actual={config[k]!r}" for k, v in seen if v != config[k])


def verify_corpus(
    index: Any,
    namespace: str,
    chunks: Sequence[Chunk],
    embeddings: Embeddings,
    secret: str | None = None,
    *,
    min_tokens: int = 0,
) -> None:
    """Verifica que el namespace tenga exactamente el corpus local (mismos ids, hashes y configuración).

    Así la búsqueda semántica (Pinecone) y la léxica (BM25, construida desde el corpus local) trabajan sobre los
    mismos chunks con los mismos ids. Ante cualquier diferencia pide reindexar en lugar de mezclar corpus.
    """
    with pinecone_errors("verificar el corpus indexado", secret):
        stored = fetch_metadata(index, namespace, list_ids(index, namespace))
    if not stored:
        raise KnowledgeBaseError(f"El namespace '{namespace}' está vacío. Indexar antes: python ingestar_pinecone.py")
    mismatch = _config_mismatch(stored, index_config(embeddings, min_tokens))
    if mismatch:
        raise KnowledgeBaseError(
            "El índice de Pinecone se armó con otra configuración (" + "; ".join(mismatch) + "). "
            "Reindexar con: python ingestar_pinecone.py --reconstruir"
        )
    local = {c.id: c.sha256 for c in chunks}
    remote = {vid: meta.get("sha256") for vid, meta in stored.items()}
    if local != remote:
        missing, extra = sorted(set(local) - set(remote)), sorted(set(remote) - set(local))
        changed = sorted(i for i in set(local) & set(remote) if local[i] != remote[i])
        raise KnowledgeBaseError(
            "El índice de Pinecone no coincide con data/ "
            f"(faltan {len(missing)}, sobran {len(extra)}, cambiaron {len(changed)}). "
            "Sincronizar con: python ingestar_pinecone.py"
        )


# --- Ingesta -------------------------------------------------------------------------------------------------------


def ingest_pinecone(
    embeddings: Embeddings,
    index: Any,
    chunks: Sequence[Chunk],
    *,
    namespace: str = DEFAULT_NAMESPACE,
    rebuild: bool = False,
    batch_size: int = UPSERT_BATCH_SIZE,
    secret: str | None = None,
    min_tokens: int = 0,
) -> IngestReport:
    """Sincroniza el namespace con el corpus local. Idempotente: repetirla sin cambios no escribe nada."""
    if not 1 <= batch_size <= 1000:
        raise ValueError("batch_size debe estar entre 1 y 1000")
    config = index_config(embeddings, min_tokens)
    with pinecone_errors("leer los vectores existentes", secret):
        existing = list_ids(index, namespace)
        if rebuild:
            if existing:
                index.delete(delete_all=True, namespace=namespace)
            # No se vuelve a listar: Pinecone es eventualmente consistente y podría devolver todavía los vectores
            # borrados, con los mismos hashes, y la ingesta los daría por "sin cambios". Tras reconstruir se sube todo.
            stored: dict[str, dict[str, Any]] = {}
        else:
            stored = fetch_metadata(index, namespace, existing)
    mismatch = _config_mismatch(stored, config)
    if mismatch:
        raise KnowledgeBaseError(
            "El namespace de Pinecone se indexó con otra configuración (" + "; ".join(mismatch) + "). "
            "Reindexar con: python ingestar_pinecone.py --reconstruir"
        )

    previous = {vid: meta.get("sha256") for vid, meta in stored.items()}
    by_id = {c.id: c for c in chunks}
    if len(by_id) != len(chunks):
        raise KnowledgeBaseError("El corpus tiene ids de chunk repetidos")
    changed = [c for c in chunks if previous.get(c.id) != c.sha256]
    stale = sorted(set(previous) - set(by_id))

    with pinecone_errors("escribir los vectores", secret):
        for batch in _batches(changed, batch_size):
            vectors = embeddings.embed_documents([c.texto for c in batch])
            index.upsert(
                vectors=[
                    {"id": c.id, "values": list(v), "metadata": chunk_metadata(c, config)}
                    for c, v in zip(batch, vectors, strict=True)
                ],
                namespace=namespace,
                show_progress=False,
            )
        if stale:
            index.delete(ids=stale, namespace=namespace)

    nuevos = sum(1 for c in changed if c.id not in previous)
    totals: dict[str, int] = {}
    for c in chunks:
        totals[c.documento] = c.total
    return IngestReport(
        documentos=totals,
        nuevos=nuevos,
        actualizados=len(changed) - nuevos,
        sin_cambios=len(chunks) - len(changed),
        eliminados=len(stale),
        total=len(chunks),
    )


# --- Recuperación semántica ----------------------------------------------------------------------------------------


def chunk_document(chunk: Chunk) -> Document:
    """El chunk como `Document` de LangChain, con la misma identidad (`chunk_id`) en los dos caminos de búsqueda."""
    return Document(
        page_content=chunk.texto,
        metadata={
            "chunk_id": chunk.id,
            "documento": chunk.documento,
            "categoria": chunk.categoria,
            "fragmento": chunk.indice,
        },
    )


class PineconeRetriever(BaseRetriever):
    """Búsqueda semántica en Pinecone con el mismo modelo de embeddings que la ingesta.

    Devuelve hasta `k` chunks con similitud coseno >= `min_similarity` (mismo criterio que el Módulo 3), cada uno con
    `similitud` en la metadata. El texto viene de la metadata del vector, así que no depende de otra base.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: Any
    embeddings: Embeddings
    namespace: str = DEFAULT_NAMESPACE
    k: int = 10
    min_similarity: float = 0.30
    secret: str | None = None

    def _to_documents(self, response: Any) -> list[Document]:
        documents = []
        for match in response.matches:
            score = float(match.score)
            meta = match.metadata or {}
            if score < self.min_similarity or "texto" not in meta:
                continue
            documents.append(
                Document(
                    page_content=str(meta["texto"]),
                    metadata={
                        "chunk_id": str(match.id),
                        "documento": str(meta.get("documento", "")),
                        "categoria": str(meta.get("categoria", "")),
                        "fragmento": int(meta.get("fragmento", 0)),
                        "similitud": round(score, 4),
                    },
                )
            )
        return documents

    def _query(self, vector: list[float]) -> Any:
        with pinecone_errors("buscar en el índice", self.secret):
            return self.index.query(vector=vector, top_k=self.k, namespace=self.namespace, include_metadata=True)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self._to_documents(self._query(self.embeddings.embed_query(query)))

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = await self.embeddings.aembed_query(query)
        return self._to_documents(await asyncio.to_thread(self._query, vector))
