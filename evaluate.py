"""Evaluación cuantitativa de la recuperación (Módulo 4): Precision@5 y Recall@5 sobre el Golden Set.

Uso (antes: python ingestar_pinecone.py):
    python evaluate.py                         # búsqueda híbrida (RAGSystem) sobre golden_set.json
    python evaluate.py --modo todos            # híbrida, solo semántica (Pinecone) y solo léxica (BM25)
    python evaluate.py --salida resultados.json
    python evaluate.py --corpus ampliado --golden benchmark/evaluacion.json --modo todos

Granularidad: chunk. Para cada pregunta se toman los primeros k ids de chunk recuperados (sin repetir) y se comparan
con los ids relevantes etiquetados en el Golden Set:
    Precision@k = relevantes recuperados en el top-k / k
    Recall@k    = relevantes recuperados en el top-k / total de relevantes de la pregunta
Si una búsqueda devuelve menos de k chunks, el denominador de Precision@k sigue siendo k (los lugares vacíos cuentan
como no relevantes). Antes de medir, se verifica que cada chunk etiquetado exista en el corpus actual y contenga su
frase de evidencia: si el chunking cambió, las etiquetas no se reinterpretan en silencio.

No llama a ningún LLM: solo usa Pinecone (búsqueda semántica) y BM25 local. Necesita PINECONE_API_KEY.
Códigos de salida: 0 éxito, 2 configuración, Golden Set o índice inválidos, 1 otro error.
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from errors import ConfigurationError, KnowledgeBaseError, LLMError
from rag.documents import (
    CORPORA,
    PROJECT_ROOT,
    RECURSIVE_CHUNK_OVERLAP,
    RECURSIVE_CHUNK_SIZE,
    TOKENIZER_NAME,
    Chunk,
)
from rag.hybrid import RAGSystem, create_hybrid_rag_from_env

GOLDEN_SET_PATH = PROJECT_ROOT / "golden_set.json"
Modo = Literal["hibrido", "semantico", "lexico"]
MODOS: tuple[Modo, ...] = ("hibrido", "semantico", "lexico")

_Texto = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# --- Golden Set ----------------------------------------------------------------------------------------------------


class Relevante(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: _Texto
    evidencia: _Texto  # frase que debe aparecer en el chunk: hace trazable y verificable la etiqueta

    @property
    def documento(self) -> str:
        return self.chunk_id.rsplit("#", 1)[0]


class PreguntaGolden(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: _Texto
    pregunta: _Texto
    tipo: Literal["identificador", "parafrasis", "multi_documento"] | None = None
    documentos_fuente: list[_Texto] = Field(min_length=1)
    relevantes: list[Relevante] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistente(self) -> Self:
        ids = [r.chunk_id for r in self.relevantes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.id}: chunk_id repetido en relevantes")
        if {r.documento for r in self.relevantes} != set(self.documentos_fuente):
            raise ValueError(f"{self.id}: documentos_fuente no coincide con los documentos de los chunks relevantes")
        return self


class Chunking(BaseModel):
    model_config = ConfigDict(extra="forbid")

    splitter: Literal["RecursiveCharacterTextSplitter"]
    tokenizer: str
    chunk_size: int
    chunk_overlap: int
    min_tokens: int = 0


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    descripcion: str
    k: int = Field(ge=1, le=20)
    granularidad: Literal["chunk"]
    chunking: Chunking
    criterio_relevancia: _Texto
    preguntas: list[PreguntaGolden] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_unicos(self) -> Self:
        ids = [p.id for p in self.preguntas]
        if len(set(ids)) != len(ids):
            raise ValueError("ids de pregunta repetidos")
        return self


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> GoldenSet:
    try:
        return GoldenSet.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise KnowledgeBaseError(f"No se pudo leer el Golden Set {path.name}: {type(exc).__name__}") from None
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False))
        raise KnowledgeBaseError(f"Golden Set inválido: {details}") from None


def validate_labels(golden: GoldenSet, chunks: Sequence[Chunk], *, min_tokens: int = 0) -> None:
    """Las etiquetas deben corresponder al corpus y al chunking actuales; si no, no se calcula nada."""
    expected = {
        "tokenizer": TOKENIZER_NAME,
        "chunk_size": RECURSIVE_CHUNK_SIZE,
        "chunk_overlap": RECURSIVE_CHUNK_OVERLAP,
        "min_tokens": min_tokens,
    }
    problems = [
        f"chunking.{k}={getattr(golden.chunking, k)!r} (actual {v!r})"
        for k, v in expected.items()
        if getattr(golden.chunking, k) != v
    ]
    by_id = {c.id: c for c in chunks}
    for pregunta in golden.preguntas:
        for relevante in pregunta.relevantes:
            chunk = by_id.get(relevante.chunk_id)
            if chunk is None:
                problems.append(f"{pregunta.id}: {relevante.chunk_id} no existe en el corpus")
            elif relevante.evidencia not in chunk.texto:
                problems.append(f"{pregunta.id}: la evidencia ya no está en {relevante.chunk_id}")
    if problems:
        raise KnowledgeBaseError("El Golden Set no corresponde al corpus actual: " + "; ".join(problems))


# --- Métricas ------------------------------------------------------------------------------------------------------


def top_k_unique(retrieved: Sequence[str], k: int) -> list[str]:
    """Primeros `k` ids distintos, en orden de recuperación."""
    if k < 1:
        raise ValueError("k debe ser >= 1")
    return list(dict.fromkeys(retrieved))[:k]


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Relevantes dentro del top-k dividido k (aunque se hayan recuperado menos de k)."""
    return len(set(top_k_unique(retrieved, k)) & set(relevant)) / k


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Relevantes dentro del top-k dividido el total de relevantes. Sin relevantes no está definido."""
    if not relevant:
        raise ValueError("Recall@k no está definido sin chunks relevantes")
    return len(set(top_k_unique(retrieved, k)) & set(relevant)) / len(set(relevant))


# --- Ejecución -----------------------------------------------------------------------------------------------------


async def retrieve_ids(system: RAGSystem, pregunta: str, modo: Modo) -> list[str]:
    if modo == "hibrido":
        return [f.id for f in await system.aretrieve(pregunta)]
    retriever = system.semantic if modo == "semantico" else system.lexical
    return [str(d.metadata["chunk_id"]) for d in await retriever.ainvoke(pregunta)]


async def evaluate(system: RAGSystem, golden: GoldenSet, modo: Modo = "hibrido") -> dict[str, Any]:
    filas: list[dict[str, Any]] = []
    precisions: list[float] = []
    recalls: list[float] = []
    for p in golden.preguntas:
        relevant = [r.chunk_id for r in p.relevantes]
        retrieved = top_k_unique(await retrieve_ids(system, p.pregunta, modo), golden.k)
        precisions.append(precision_at_k(retrieved, relevant, golden.k))
        recalls.append(recall_at_k(retrieved, relevant, golden.k))
        filas.append(
            {
                "id": p.id,
                "documentos_fuente": p.documentos_fuente,
                "relevantes": relevant,
                "recuperados": retrieved,
                "aciertos": sorted(set(retrieved) & set(relevant)),
                "precision": precisions[-1],
                "recall": recalls[-1],
            }
        )
    return {
        "modo": modo,
        "k": golden.k,
        "preguntas": filas,
        "precision_media": sum(precisions) / len(precisions),
        "recall_medio": sum(recalls) / len(recalls),
    }


def print_summary(result: dict[str, Any]) -> None:
    k = result["k"]
    print(f"\nModo: {result['modo']} | k={k} | granularidad: chunk")
    print(f"{'pregunta':<9}{f'P@{k}':>7}{f'R@{k}':>7}  aciertos / relevantes")
    for f in result["preguntas"]:
        print(f"{f['id']:<9}{f['precision']:>7.2f}{f['recall']:>7.2f}  {len(f['aciertos'])}/{len(f['relevantes'])}")
        print(f"{'':<9}recuperados: {', '.join(f['recuperados']) or '(ninguno)'}")
    print(f"{'media':<9}{result['precision_media']:>7.2f}{result['recall_medio']:>7.2f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precision@5 y Recall@5 de la recuperación sobre el Golden Set.")
    parser.add_argument("--golden", type=Path, default=GOLDEN_SET_PATH, help="Golden Set (por defecto golden_set.json)")
    parser.add_argument("--corpus", choices=sorted(CORPORA), default="original", help="Corpus indexado a evaluar")
    parser.add_argument("--modo", choices=[*MODOS, "todos"], default="hibrido", help="Búsqueda a evaluar")
    parser.add_argument("--salida", type=Path, help="Guarda los resultados completos en este archivo JSON")
    return parser.parse_args(argv)


async def run(args: argparse.Namespace, system: RAGSystem | None = None) -> int:
    try:
        golden = load_golden_set(args.golden)
        corpus = CORPORA[args.corpus]
        if system is None:
            system = create_hybrid_rag_from_env(corpus=corpus)
        validate_labels(golden, list(system.chunks.values()), min_tokens=corpus.min_tokens)
        modos: Sequence[Modo] = MODOS if args.modo == "todos" else (args.modo,)
        results = [await evaluate(system, golden, modo) for modo in modos]
    except (ConfigurationError, KnowledgeBaseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print(f"Golden Set: {len(golden.preguntas)} preguntas, {sum(len(p.relevantes) for p in golden.preguntas)} chunks")
    for result in results:
        print_summary(result)
    if args.salida:
        args.salida.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"\nResultados guardados en {args.salida.name}")
    return 0


def main(argv: list[str] | None = None, system: RAGSystem | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return asyncio.run(run(parse_args(argv), system))


if __name__ == "__main__":
    sys.exit(main())
