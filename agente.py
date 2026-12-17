"""Agente de incidentes (Módulo 5): razonamiento cíclico con herramientas y memoria persistente en SQLite.

Uso (antes: python ingestar.py y completar .env; cada pregunta hace llamadas pagas al LLM):
    python agente.py --thread demo "Investigá el incidente INC-1042 y proponé los pasos a seguir, con referencias."
    python agente.py --thread demo "¿Qué incidente estábamos viendo?"     # otro proceso, misma conversación
    python agente.py --thread demo --historial                            # lee SQLite; no llama al LLM
    python agente.py --grafo                                              # diagrama Mermaid del grafo compilado

Cada ejecución es un turno. `--traza archivo.json` guarda la traza observable (nunca claves ni prompts).
Códigos de salida: 0 éxito, 2 configuración, entrada o índice inválidos, 1 otro error.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from agent import AgenteIncidentes, abrir_checkpointer, build_graph, build_tools, cargar_incidentes, leer_historial
from agent.runtime import MEMORIA_PATH, RECURSION_LIMIT, describir_mensaje, huella_del_codigo
from agent.schemas import MAX_FRAGMENTOS
from clients.contador import Contador
from clients.langchain_client import build_chat_model
from config import load_config
from errors import ConfigurationError, InvalidInputError, KnowledgeBaseError, LLMBadRequestError, LLMError
from rag.chain import FragmentRetriever
from rag.store import CHROMA_DIR, LocalEmbeddings, Retriever

MAX_LLAMADAS_LLM = 8


class ContadorAcotado(Contador):
    """Cuenta solicitudes (reintentos incluidos) y tokens, y corta antes de superar el máximo por ejecución."""

    raise_error = True  # sin esto, LangChain registraría la excepción y seguiría

    def __init__(self, maximo: int) -> None:
        super().__init__()
        self.maximo = maximo

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        if self.llamadas >= self.maximo:
            raise LLMBadRequestError(f"Se alcanzó el máximo de {self.maximo} llamadas al LLM por ejecución")
        super().on_chat_model_start(serialized, messages, run_id=run_id, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agente de incidentes DevOps con memoria persistente.")
    parser.add_argument("pregunta", nargs="?", help="Mensaje del usuario (un turno)")
    parser.add_argument("--thread", default="demo", help="thread_id de la conversación (por defecto 'demo')")
    parser.add_argument("--memoria", type=Path, default=MEMORIA_PATH, help="Archivo SQLite de los checkpoints")
    parser.add_argument("--db-dir", type=Path, default=CHROMA_DIR, help="Índice de runbooks (por defecto chroma_db/)")
    parser.add_argument("--historial", action="store_true", help="Muestra el historial guardado del hilo y termina")
    parser.add_argument("--grafo", action="store_true", help="Imprime el diagrama Mermaid del grafo y termina")
    parser.add_argument("--traza", type=Path, help="Guarda la traza del turno en este archivo JSON")
    parser.add_argument(
        "--max-pasos", type=int, default=RECURSION_LIMIT, help=f"recursion_limit (por defecto {RECURSION_LIMIT})"
    )
    parser.add_argument(
        "--max-llamadas", type=int, default=MAX_LLAMADAS_LLM, help="Máximo de solicitudes al LLM en esta ejecución"
    )
    parser.add_argument("--provider", choices=["openai", "anthropic"], help="Sobrescribe LLM_PROVIDER")
    parser.add_argument("--model", help="Sobrescribe LLM_MODEL")
    return parser.parse_args(argv)


def imprimir_traza(traza: dict[str, Any]) -> None:
    print(f"[hilo {traza['thread_id']}] mensajes recuperados de SQLite: {len(traza['historial_recuperado'])}")
    for paso in traza["pasos"]:
        print(f"  {paso['paso']}. {paso['nodo']} -> {paso['siguiente']}")
        for m in paso["mensajes"]:
            for llamada in m.get("llamadas", []):
                print(f"       pide {llamada['herramienta']} {json.dumps(llamada['argumentos'], ensure_ascii=False)}")
            if m["rol"] == "tool":
                r = m["resultado"]
                ids = [f["id"] for f in r.get("fragmentos", [])] or [r.get("incidente", {}).get("id", "")]
                print(f"       {m['herramienta']}: {r.get('estado')} {r.get('codigo_error', '')} {', '.join(ids)}")
        if "rechazo" in paso:
            print(f"       respuesta rechazada: {paso['rechazo']}")
    v = traza["verificacion"]
    print(f"\n{traza['respuesta']}\n")
    print(f"tipo: {v['tipo']} | fuentes: {', '.join(v['fuentes'] + v['incidentes']) or 'ninguna'}")
    print(
        f"llamadas al LLM: {traza['llamadas_llm']} | tokens: {traza['tokens_entrada']} entrada, "
        f"{traza['tokens_salida']} salida"
    )


async def mostrar_historial(args: argparse.Namespace) -> None:
    if not args.memoria.is_file():
        raise InvalidInputError(f"No existe el archivo de memoria {args.memoria.name}")
    async with abrir_checkpointer(args.memoria) as checkpointer:
        mensajes = await leer_historial(checkpointer, args.thread)
    print(f"[hilo {args.thread}] {len(mensajes)} mensajes guardados")
    for m in mensajes:
        print(json.dumps(describir_mensaje(m), ensure_ascii=False))


async def run(
    args: argparse.Namespace, modelo: BaseChatModel | None = None, retriever: FragmentRetriever | None = None
) -> int:
    contador = ContadorAcotado(args.max_llamadas)
    ejecucion: dict[str, Any] = {
        "pid": os.getpid(),
        "huella_codigo": huella_del_codigo(),
        "proveedor": "simulado",
        "modelo": "simulado",
    }
    traza: dict[str, Any] = {}
    secret = None
    try:
        if args.historial:
            await mostrar_historial(args)
            return 0
        if not args.pregunta or not args.pregunta.strip():
            raise InvalidInputError("Falta la pregunta (o --historial / --grafo)")
        if modelo is None:
            config = load_config(args.provider, args.model)
            modelo, secret = build_chat_model(config), config.api_key.get_secret_value()
            ejecucion |= {"proveedor": config.provider, "modelo": config.model}
        tools = build_tools(
            retriever or Retriever(LocalEmbeddings(), db_dir=args.db_dir, top_k=MAX_FRAGMENTOS), cargar_incidentes()
        )
        async with abrir_checkpointer(args.memoria) as checkpointer:
            grafo = build_graph(modelo, tools, checkpointer, secret=secret)
            agente = AgenteIncidentes(grafo, recursion_limit=args.max_pasos, secret=secret, callbacks=[contador])
            traza = await agente.preguntar(args.pregunta, args.thread)
    except (ConfigurationError, InvalidInputError, KnowledgeBaseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        traza = {"thread_id": args.thread, "pregunta": args.pregunta, "error": type(exc).__name__}
    consumo = {
        "llamadas_llm": contador.llamadas,
        "tokens_entrada": contador.tokens_entrada,
        "tokens_salida": contador.tokens_salida,
    }
    traza = {"ejecucion": ejecucion, **traza, **consumo}
    if args.traza:
        args.traza.parent.mkdir(parents=True, exist_ok=True)
        texto = json.dumps(traza, ensure_ascii=False, indent=2) + "\n"
        args.traza.write_text(texto, encoding="utf-8", newline="\n")
    if "error" in traza:
        return 1
    imprimir_traza(traza)
    return 0


def mostrar_grafo() -> None:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class SinModelo(FakeMessagesListChatModel):
        """Solo para compilar y dibujar el grafo, sin credenciales."""

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

    tools = build_tools(Retriever(LocalEmbeddings()), {})
    print(build_graph(SinModelo(responses=[]), tools).get_graph().draw_mermaid())


def main(
    argv: list[str] | None = None, modelo: BaseChatModel | None = None, retriever: FragmentRetriever | None = None
) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # El proyecto no usa LangSmith: se apaga aunque el entorno lo active, para no enviar conversaciones afuera.
    os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.grafo:
        mostrar_grafo()
        return 0
    return asyncio.run(run(args, modelo, retriever))


if __name__ == "__main__":
    sys.exit(main())
