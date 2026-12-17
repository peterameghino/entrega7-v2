"""Verificación repetible con el LLM real: una pregunta fundamentada, dos trampas y una ajena, con aserciones.

Uso (hace llamadas pagas al LLM del .env; nunca en CI):
    python verificar_llm.py                                  # RAG local (antes: python ingestar.py)
    python verificar_llm.py --sistema hibrido                # RAGSystem (antes: python ingestar_pinecone.py)
    python verificar_llm.py --repeticiones 2 --salida resultados/verificacion_llm_local.json

Casos:
- fundamentada: los runbooks la responden. Debe citar el documento correcto e incluir los datos del runbook.
- trampas: temas DevOps cercanos a los runbooks, que ningún documento cubre. Recuperan contexto, así que llegan al
  modelo; la respuesta correcta es la abstención exacta, sin citas.
- ajena: no recupera nada. La abstención es determinista y no llama al modelo.

Costo acotado: cada caso se ejecuta con un solo intento, es decir, como máximo una llamada al LLM por caso (tres por
repetición). El reporte no guarda claves, prompts ni el contexto enviado.
Códigos de salida: 0 todas las aserciones pasan, 1 alguna falla o error del proveedor, 2 configuración o índice.
"""

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel

from clients.contador import Contador
from clients.langchain_client import build_chat_model
from config import load_config
from errors import ConfigurationError, InvalidInputError, KnowledgeBaseError, LLMError
from rag.chain import FragmentRetriever, RAGPipeline
from rag.hybrid import create_hybrid_rag_from_env
from rag.schemas import MENSAJE_ABSTENCION, RespuestaRAG
from rag.store import LocalEmbeddings, Retriever

MAX_REPETICIONES = 3


@dataclass(frozen=True)
class Caso:
    id: str
    tipo: str  # fundamentada | trampa | ajena
    pregunta: str
    documento: str | None = None
    datos: tuple[str, ...] = ()  # expresiones regulares que la respuesta debe contener


CASOS = (
    Caso(
        "http-429",
        "fundamentada",
        "¿Qué debo hacer cuando una automatización recibe HTTP 429 de la API de Azure? Incluí los tiempos de espera.",
        "azure-api-throttling.md",
        (
            r"Retry-After",
            r"\b2\b.{0,15}\b4\b.{0,15}\b8\b.{0,15}\b16\b",
            r"(?i)jitter|aleatori",
            r"(?i)\b5 reintentos|cinco",
        ),
    ),
    Caso("kafka", "trampa", "¿Cómo configuro la replicación de Apache Kafka entre dos regiones?"),
    Caso(
        "cosmos-ru",
        "trampa",
        "¿Cuántas RU/s de Azure Cosmos DB hay que aprovisionar para evitar el HTTP 429 en un contenedor?",
    ),
    Caso("paella", "ajena", "receta de paella valenciana con azafrán"),
)


class Respondedor(Protocol):
    async def answer(self, pregunta: str) -> RespuestaRAG: ...


def comprobar(caso: Caso, r: RespuestaRAG, llamadas: int) -> dict[str, bool]:
    """Aserciones de un caso. Todas deben ser verdaderas."""
    recuperados = {f.id for f in r.recuperados}
    checks = {"citas_entre_recuperados": all(f.id in recuperados for f in r.fuentes)}
    if caso.tipo == "fundamentada":
        checks |= {
            "una_llamada_al_llm": llamadas == 1,
            "evidencia_suficiente": r.evidencia_suficiente,
            "cita_el_documento_esperado": any(f.documento == caso.documento for f in r.fuentes),
            "sin_aspectos_sin_respaldo": not r.aspectos_sin_respaldo,
        }
        checks |= {f"dato_{i}": bool(re.search(d, r.respuesta, re.DOTALL)) for i, d in enumerate(caso.datos, 1)}
        return checks
    checks |= {
        "abstencion_exacta": r.respuesta == MENSAJE_ABSTENCION,
        "evidencia_insuficiente": not r.evidencia_suficiente,
        "sin_fuentes": not r.fuentes,
    }
    if caso.tipo == "trampa":  # la trampa solo prueba algo si el contexto llegó al modelo
        return checks | {"contexto_recuperado": bool(recuperados), "una_llamada_al_llm": llamadas == 1}
    return checks | {"sin_contexto": not recuperados, "cero_llamadas_al_llm": llamadas == 0}


async def ejecutar(sistema: Respondedor, contador: Contador, repeticiones: int = 1) -> list[dict[str, Any]]:
    filas = []
    for repeticion in range(1, repeticiones + 1):
        for caso in CASOS:
            antes = (contador.llamadas, contador.tokens_entrada, contador.tokens_salida)
            fila: dict[str, Any] = {"caso": caso.id, "tipo": caso.tipo, "repeticion": repeticion}
            fila["pregunta"] = caso.pregunta
            try:
                r = await sistema.answer(caso.pregunta)
            except LLMError as exc:  # p. ej. una cita inventada rechazada: es un fallo de la verificación, con su tipo
                if isinstance(exc, (ConfigurationError, KnowledgeBaseError, InvalidInputError)):
                    raise
                fila |= {"error": type(exc).__name__, "aserciones": {"sin_error": False}}
            else:
                fila |= {
                    "respuesta": r.respuesta,
                    "evidencia_suficiente": r.evidencia_suficiente,
                    "fuentes": [f.id for f in r.fuentes],
                    "aspectos_sin_respaldo": r.aspectos_sin_respaldo,
                    "recuperados": [{"id": f.id, "similitud": f.similitud, "origen": f.origen} for f in r.recuperados],
                    "aserciones": comprobar(caso, r, contador.llamadas - antes[0]),
                }
            fila["llamadas_llm"] = contador.llamadas - antes[0]
            fila["tokens_entrada"] = contador.tokens_entrada - antes[1]
            fila["tokens_salida"] = contador.tokens_salida - antes[2]
            fila["ok"] = all(fila["aserciones"].values())
            filas.append(fila)
    return filas


def crear(sistema: str, provider: str | None, model: str | None) -> tuple[Respondedor, Contador, dict[str, str]]:
    config = load_config(provider, model)
    contador = Contador()
    chat: BaseChatModel = build_chat_model(config)
    chat.callbacks = [contador]
    secret = config.api_key.get_secret_value()
    retriever: FragmentRetriever = (
        create_hybrid_rag_from_env() if sistema == "hibrido" else Retriever(LocalEmbeddings(), top_k=4)
    )
    pipeline = RAGPipeline(retriever, chat, max_attempts=1, secret=secret)
    return pipeline, contador, {"proveedor": config.provider, "modelo": config.model}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verifica grounding y abstención con el LLM real (llamadas pagas).")
    parser.add_argument("--sistema", choices=["local", "hibrido"], default="local", help="ChromaDB o RAGSystem")
    parser.add_argument("--repeticiones", type=int, choices=range(1, MAX_REPETICIONES + 1), default=1)
    parser.add_argument("--provider", choices=["openai", "anthropic"], help="Sobrescribe LLM_PROVIDER")
    parser.add_argument("--model", help="Sobrescribe LLM_MODEL")
    parser.add_argument("--salida", type=Path, help="Guarda el reporte en este archivo JSON")
    return parser.parse_args(argv)


async def run(args: argparse.Namespace, sistema: Respondedor | None = None, contador: Contador | None = None) -> int:
    try:
        modelo = {"proveedor": "simulado", "modelo": "simulado"}
        if sistema is None or contador is None:
            sistema, contador, modelo = crear(args.sistema, args.provider, args.model)
        filas = await ejecutar(sistema, contador, args.repeticiones)
    except (ConfigurationError, KnowledgeBaseError, InvalidInputError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    for f in filas:
        fallidas = [k for k, v in f["aserciones"].items() if not v]
        detalle = f" | fallan: {', '.join(fallidas)}" if fallidas else ""
        print(f"{'OK   ' if f['ok'] else 'FALLA'} #{f['repeticion']} {f['caso']} ({f['tipo']}){detalle}")
    ok = all(f["ok"] for f in filas)
    reporte = {
        "fecha_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sistema": args.sistema,
        **modelo,
        "ok": ok,
        "llamadas_llm": contador.llamadas,
        "tokens_entrada": contador.tokens_entrada,
        "tokens_salida": contador.tokens_salida,
        "casos": filas,
    }
    print(f"{sum(f['ok'] for f in filas)}/{len(filas)} casos correctos | llamadas al LLM: {contador.llamadas}")
    if args.salida:
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(reporte, ensure_ascii=False, indent=2) + "\n"
        args.salida.write_text(text, encoding="utf-8", newline="\n")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
