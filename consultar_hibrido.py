"""Consulta híbrida del Módulo 4: pregunta -> RAGSystem (Pinecone + BM25 + EnsembleRetriever) -> top-5.

Uso (antes: python ingestar_pinecone.py):
    python consultar_hibrido.py "¿Qué significa exit code 137 en un pod?"     # solo recuperación (sin LLM)
    python consultar_hibrido.py --responder "¿Cómo libero el lock de Terraform?" # + respuesta validada con citas

Sin --responder no usa ningún LLM: muestra los 5 chunks fusionados con su origen (semántica, léxica o ambas) y la
similitud semántica cuando existe. Con --responder usa la configuración LLM del .env, igual que ejemplo_rag.py.
Códigos de salida: 0 éxito, 2 configuración, entrada o índice inválidos, 1 otro error.
"""

import argparse
import asyncio
import logging
import os
import sys

from errors import ConfigurationError, InvalidInputError, KnowledgeBaseError, LLMError
from rag.hybrid import RAGSystem, create_hybrid_rag_from_env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Búsqueda híbrida sobre los runbooks indexados en Pinecone.")
    parser.add_argument("pregunta", help="Pregunta a buscar")
    parser.add_argument("--responder", action="store_true", help="Genera la respuesta con el LLM del .env")
    parser.add_argument("--provider", choices=["openai", "anthropic"], help="Sobrescribe LLM_PROVIDER")
    parser.add_argument("--model", help="Sobrescribe LLM_MODEL")
    return parser.parse_args(argv)


async def run(args: argparse.Namespace, system: RAGSystem | None = None) -> int:
    try:
        if not args.pregunta.strip() or len(args.pregunta) > 1000:
            raise InvalidInputError("La pregunta debe tener entre 1 y 1000 caracteres")
        if system is None:
            system = create_hybrid_rag_from_env(with_model=args.responder, provider=args.provider, model=args.model)
        if args.responder:
            print((await system.answer(args.pregunta)).model_dump_json(indent=2))
            return 0
        fragmentos = await system.aretrieve(args.pregunta)
    except (ConfigurationError, InvalidInputError, KnowledgeBaseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    if not fragmentos:
        print("Ningún chunk relevante: el sistema se abstendría sin llamar al LLM.")
    for posicion, f in enumerate(fragmentos, 1):
        similitud = f"{f.similitud:.4f}" if f.similitud is not None else "n/d (solo BM25)"
        print(f"{posicion}. {f.id} | origen: {f.origen} | similitud: {similitud}")
        print("   " + " ".join(f.texto.split())[:160])
    return 0


def main(argv: list[str] | None = None, system: RAGSystem | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return asyncio.run(run(parse_args(argv), system))


if __name__ == "__main__":
    sys.exit(main())
