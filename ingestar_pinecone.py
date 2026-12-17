"""Ingesta del Módulo 4: data/ -> RecursiveCharacterTextSplitter (600/80 tokens) -> embeddings locales -> Pinecone.

Uso:
    python ingestar_pinecone.py                  # crea el índice si no existe y sincroniza el namespace con data/
    python ingestar_pinecone.py --solo-indice    # solo crea (si falta) y valida el índice, sin subir vectores
    python ingestar_pinecone.py --reconstruir    # borra los vectores del namespace y vuelve a subir todo
    python ingestar_pinecone.py --corpus ampliado  # data/ + data_ampliado/ en el namespace feedback-validation

Es idempotente: repetirla sin cambios en data/ no sube ni borra nada. Nunca borra ni modifica un índice existente:
si es incompatible (otra dimensión o métrica) se detiene con un error. Necesita PINECONE_API_KEY (no usa LLM).
Códigos de salida: 0 éxito, 2 configuración, índice o corpus inválidos, 1 otro error.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from errors import ConfigurationError, KnowledgeBaseError
from ingestar import mostrar
from rag.documents import (
    CORPORA,
    CORPUS_ORIGINAL,
    DATA_DIR,
    RECURSIVE_CHUNK_OVERLAP,
    RECURSIVE_CHUNK_SIZE,
    load_corpus,
    load_recursive_chunks,
)
from rag.pinecone_store import (
    EMBEDDING_DIMENSION,
    METRIC,
    UPSERT_BATCH_SIZE,
    PineconeSettings,
    corpus_namespace,
    create_client,
    ensure_index,
    ingest_pinecone,
    pinecone_errors,
)
from rag.store import LocalEmbeddings, model_name_of


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indexa los documentos de data/ en Pinecone Serverless.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Carpeta de documentos (por defecto data/)")
    parser.add_argument(
        "--corpus", choices=sorted(CORPORA), default="original", help="Corpus a indexar (por defecto original)"
    )
    parser.add_argument("--solo-indice", action="store_true", help="Solo crea/valida el índice, sin subir vectores")
    parser.add_argument("--reconstruir", action="store_true", help="Borra los vectores del namespace antes de indexar")
    parser.add_argument(
        "--lote", type=int, default=UPSERT_BATCH_SIZE, help=f"Vectores por upsert (por defecto {UPSERT_BATCH_SIZE})"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, embeddings: Embeddings | None = None, client: Any = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    args = parse_args(argv)
    try:
        if not 1 <= args.lote <= 1000:
            raise ConfigurationError("--lote debe estar entre 1 y 1000")
        corpus = CORPORA[args.corpus]
        if corpus != CORPUS_ORIGINAL and args.data_dir != DATA_DIR:
            raise ConfigurationError("--data-dir solo se puede usar con --corpus original")
        settings = PineconeSettings.from_env()
        secret = settings.api_key.get_secret_value()
        namespace = corpus_namespace(corpus, settings.namespace)
        client = client or create_client(settings)
        print(
            f"Índice '{settings.index_name}' ({settings.cloud}/{settings.region}, {EMBEDDING_DIMENSION} dims, "
            f"{METRIC}) | namespace '{namespace}'"
        )
        model, created = ensure_index(client, settings, create=True)
        print("Índice creado." if created else "El índice ya existía y es compatible.")
        if args.solo_indice:
            return 0
        chunks = load_recursive_chunks(args.data_dir) if corpus == CORPUS_ORIGINAL else load_corpus(corpus)
        dirs = [args.data_dir] if corpus == CORPUS_ORIGINAL else corpus.dirs
        embeddings = embeddings or LocalEmbeddings(max_tokens=corpus.embedding_tokens)
        print(f"Documentos: {', '.join(mostrar(d) for d in dirs)} | {len(chunks)} chunks")
        print(
            f"Chunking: RecursiveCharacterTextSplitter, {RECURSIVE_CHUNK_SIZE} tokens, solapamiento "
            f"{RECURSIVE_CHUNK_OVERLAP} | Embeddings: {model_name_of(embeddings)}"
        )
        print("Cargando el modelo de embeddings (la primera vez se descarga, ~640 MB)...", flush=True)
        with pinecone_errors("abrir el índice", secret):
            index = client.index(host=model.host)
        report = ingest_pinecone(
            embeddings,
            index,
            chunks,
            namespace=namespace,
            min_tokens=corpus.min_tokens,
            rebuild=args.reconstruir,
            batch_size=args.lote,
            secret=secret,
        )
    except (ConfigurationError, KnowledgeBaseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    for documento, n in report.documentos.items():
        print(f"  {documento}: {n} chunk(s)")
    print(
        f"Namespace '{namespace}': {report.total} chunks (nuevos {report.nuevos}, actualizados "
        f"{report.actualizados}, sin cambios {report.sin_cambios}, eliminados {report.eliminados})"
    )
    print("Nota: Pinecone es eventualmente consistente; los vectores recién subidos pueden tardar unos segundos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
