"""Comparación de pesos semántico/léxico de la fusión híbrida (corpus ampliado), con ajuste y evaluación separados.

Uso (antes: python ingestar_pinecone.py --corpus ampliado):
    python comparar_pesos.py --salida resultados/comparacion_pesos.json   # en vivo: necesita PINECONE_API_KEY, sin LLM
    python comparar_pesos.py --verificar resultados/comparacion_pesos.json  # sin credenciales ni red: recalcula todo

Protocolo, fijado antes de medir:
1. Grilla cerrada `PESOS` (cinco combinaciones).
2. Se elige con `benchmark/ajuste.json`: mayor Recall@5 medio; empate, mayor MRR; empate, la más cercana a 0.5/0.5;
   empate, la primera de la grilla.
3. Se informa sobre `benchmark/evaluacion.json`, que no interviene en la elección. Se publican todas las combinaciones.
Ninguno de los dos archivos es `golden_set.json` (el de la Pre-entrega 4), que no se usa acá. El resultado no cambia el
valor por defecto de `RAGSystem` (0.5/0.5).

El archivo guarda los candidatos de cada búsqueda por pregunta: la fusión y las métricas se pueden recalcular desde él.
Códigos de salida: 0 éxito, 2 configuración, índice o archivo inválidos, 1 otro error o verificación fallida.
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from errors import ConfigurationError, KnowledgeBaseError, LLMError
from evaluate import (
    GoldenSet,
    load_golden_set,
    precision_at_k,
    recall_at_k,
    retrieve_ids,
    top_k_unique,
    validate_labels,
)
from rag.documents import CORPUS_AMPLIADO, PROJECT_ROOT, load_corpus
from rag.hybrid import RAGSystem, create_hybrid_rag_from_env

AJUSTE_PATH = PROJECT_ROOT / "benchmark" / "ajuste.json"
EVALUACION_PATH = PROJECT_ROOT / "benchmark" / "evaluacion.json"
Pesos = tuple[float, float]  # (semántico, léxico)
PESOS: tuple[Pesos, ...] = ((0.3, 0.7), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3))
Candidatos = dict[str, dict[str, list[str]]]  # id de pregunta -> {"semantico": [...], "lexico": [...]}


class _SinBusqueda(BaseRetriever):
    """Marcador de posición: acá solo se usa la fusión de `EnsembleRetriever`, sobre listas ya recuperadas."""

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        raise NotImplementedError


def fusionar(semantico: Sequence[str], lexico: Sequence[str], pesos: Pesos) -> list[str]:
    """Fusión RRF ponderada del mismo `EnsembleRetriever` que usa `RAGSystem`, sobre dos rankings de ids."""
    ensemble = EnsembleRetriever(retrievers=[_SinBusqueda(), _SinBusqueda()], weights=list(pesos), id_key="chunk_id")
    listas = [[Document(page_content=i, metadata={"chunk_id": i}) for i in ids] for ids in (semantico, lexico)]
    return [str(d.metadata["chunk_id"]) for d in ensemble.weighted_reciprocal_rank(listas)]


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """1 / puesto del primer relevante (0 si no hay ninguno)."""
    return next((1 / i for i, chunk_id in enumerate(retrieved, 1) if chunk_id in set(relevant)), 0.0)


def medir(golden: GoldenSet, rankings: dict[str, list[str]]) -> dict[str, Any]:
    """Métricas medias (total y por tipo de pregunta) y detalle por pregunta de un ranking por pregunta."""
    filas = []
    for p in golden.preguntas:
        relevant = [r.chunk_id for r in p.relevantes]
        top = top_k_unique(rankings[p.id], golden.k)
        filas.append(
            {
                "id": p.id,
                "tipo": p.tipo,
                "relevantes": relevant,
                "recuperados": top,
                "precision": precision_at_k(top, relevant, golden.k),
                "recall": recall_at_k(top, relevant, golden.k),
                "rr": reciprocal_rank(top, relevant),
            }
        )

    def media(rows: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "n": len(rows),
            "precision": round(sum(r["precision"] for r in rows) / len(rows), 4),
            "recall": round(sum(r["recall"] for r in rows) / len(rows), 4),
            "mrr": round(sum(r["rr"] for r in rows) / len(rows), 4),
            "completas": sum(r["recall"] == 1.0 for r in rows),
        }

    tipos = sorted({str(f["tipo"]) for f in filas})
    return {
        "media": media(filas),
        "por_tipo": {t: media([f for f in filas if f["tipo"] == t]) for t in tipos},
        "preguntas": filas,
    }


def nombre(pesos: Pesos) -> str:
    return f"{pesos[0]:.1f}/{pesos[1]:.1f}"


def analizar(golden: GoldenSet, candidatos: Candidatos) -> dict[str, Any]:
    """Todas las combinaciones de pesos, más cada búsqueda por separado."""
    variantes = {nombre(w): {q: fusionar(c["semantico"], c["lexico"], w) for q, c in candidatos.items()} for w in PESOS}
    for modo in ("semantico", "lexico"):
        variantes[modo] = {q: c[modo] for q, c in candidatos.items()}
    return {v: medir(golden, rankings) for v, rankings in variantes.items()}


def elegir(ajuste: dict[str, Any]) -> Pesos:
    """Regla predefinida, aplicada solo a los resultados de ajuste."""

    def clave(w: Pesos) -> tuple[float, float, float]:
        m = ajuste[nombre(w)]["media"]
        return m["recall"], m["mrr"], -round(abs(w[0] - 0.5), 4)

    return max(PESOS, key=clave)  # max() conserva la primera ante empate total


async def recuperar(system: RAGSystem, golden: GoldenSet) -> Candidatos:
    return {
        p.id: {
            "semantico": await retrieve_ids(system, p.pregunta, "semantico"),
            "lexico": await retrieve_ids(system, p.pregunta, "lexico"),
        }
        for p in golden.preguntas
    }


def construir(sets: dict[str, GoldenSet], candidatos: dict[str, Candidatos]) -> dict[str, Any]:
    resultados = {s: analizar(sets[s], candidatos[s]) for s in sets}
    return {
        "corpus": CORPUS_AMPLIADO.nombre,
        "grilla": [list(w) for w in PESOS],
        "elegido_con_ajuste": nombre(elegir(resultados["ajuste"])),
        "candidatos": candidatos,
        "resultados": resultados,
    }


def cargar_sets() -> dict[str, GoldenSet]:
    sets = {"ajuste": load_golden_set(AJUSTE_PATH), "evaluacion": load_golden_set(EVALUACION_PATH)}
    chunks = load_corpus(CORPUS_AMPLIADO)
    for golden in sets.values():
        validate_labels(golden, chunks, min_tokens=CORPUS_AMPLIADO.min_tokens)
    return sets


def verificar(path: Path) -> bool:
    """Recalcula fusión, métricas y elección desde los candidatos guardados y las etiquetas actuales."""
    try:
        guardado = json.loads(path.read_text(encoding="utf-8"))
        return bool(construir(cargar_sets(), guardado["candidatos"]) == guardado)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise KnowledgeBaseError(f"Archivo de resultados inválido: {type(exc).__name__}") from None


def print_summary(data: dict[str, Any]) -> None:
    for conjunto, variantes in data["resultados"].items():
        print(f"\nConjunto: {conjunto}")
        print(f"{'sem/léx':<11}{'P@5':>7}{'R@5':>7}{'MRR':>7}  completas")
        for variante, r in variantes.items():
            m = r["media"]
            print(f"{variante:<11}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['mrr']:>7.3f}  {m['completas']}/{m['n']}")
    print(f"\nPesos elegidos con el conjunto de ajuste: {data['elegido_con_ajuste']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara pesos semántico/léxico sobre el corpus ampliado.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--salida", type=Path, help="Guarda candidatos y resultados en este archivo JSON")
    group.add_argument("--verificar", type=Path, help="Recalcula un archivo guardado, sin credenciales")
    return parser.parse_args(argv)


async def run(args: argparse.Namespace, system: RAGSystem | None = None) -> int:
    try:
        if args.verificar:
            ok = verificar(args.verificar)
            print("OK: los resultados se recalculan." if ok else "DIFERENCIAS con los resultados guardados.")
            return 0 if ok else 1
        sets = cargar_sets()
        if system is None:
            system = create_hybrid_rag_from_env(corpus=CORPUS_AMPLIADO)
        data = construir(sets, {s: await recuperar(system, golden) for s, golden in sets.items()})
    except (ConfigurationError, KnowledgeBaseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print_summary(data)
    if args.salida:
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        args.salida.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


def main(argv: list[str] | None = None, system: RAGSystem | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return asyncio.run(run(parse_args(argv), system))


if __name__ == "__main__":
    sys.exit(main())
