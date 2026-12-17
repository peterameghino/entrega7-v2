"""Orquestador multi-agente (Módulo 6): supervisor, investigador, analista, validador y síntesis, con SQLite.

Uso (antes: python ingestar.py y completar .env; cada consulta hace llamadas pagas al LLM):
    python orquestador.py --thread demo6 "Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos."
    python orquestador.py --thread demo6 --historial      # lee SQLite; no llama al LLM
    python orquestador.py --thread demo6 --reanudar       # continúa una consulta interrumpida desde su checkpoint
    python orquestador.py --grafo                         # diagrama Mermaid del grafo compilado (sin credenciales)

Cada ejecución es una consulta. `--traza archivo.json` guarda la traza observable (nunca claves ni prompts).
Códigos de salida: 0 éxito, 2 configuración, entrada o índice inválidos, 1 otro error.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from agent import abrir_checkpointer, build_tools, cargar_incidentes
from agent.schemas import MAX_FRAGMENTOS
from agente import ContadorAcotado
from agents.runtime import MEMORIA_PATH, Orquestador, PresupuestoAgotado, huella_del_codigo, leer_hilo
from clients.langchain_client import build_chat_model
from config import load_config
from errors import ConfigurationError, InvalidInputError, KnowledgeBaseError, LLMError
from graph import RECURSION_LIMIT, build_graph
from rag.chain import FragmentRetriever
from rag.store import CHROMA_DIR, LocalEmbeddings, Retriever

MAX_LLAMADAS_LLM = 24  # por consulta, reintentos incluidos (el peor caso de las reglas del supervisor es menor)


class ContadorPorAgente(ContadorAcotado):
    """Además del total acotado, cuenta las solicitudes de cada agente (etiqueta `agente:<nombre>`)."""

    def __init__(self, maximo: int) -> None:
        super().__init__(maximo)
        self.por_agente: Counter[str] = Counter()

    @property
    def restantes(self) -> int:
        return max(0, self.maximo - self.llamadas)

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        if self.llamadas >= self.maximo:  # un tipo propio: el runtime lo cierra como límite, no como error
            raise PresupuestoAgotado(f"Se alcanzó el máximo de {self.maximo} llamadas al LLM por ejecución")
        super().on_chat_model_start(serialized, messages, run_id=run_id, **kwargs)
        agentes = [t.split(":", 1)[1] for t in kwargs.get("tags") or [] if t.startswith("agente:")]
        self.por_agente[agentes[-1] if agentes else "desconocido"] += 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orquestador multi-agente de incidentes DevOps (Módulo 6).")
    parser.add_argument("pregunta", nargs="?", help="Consulta del usuario")
    parser.add_argument("--thread", default="demo6", help="thread_id de la conversación (por defecto 'demo6')")
    parser.add_argument("--memoria", type=Path, default=MEMORIA_PATH, help="Archivo SQLite de los checkpoints")
    parser.add_argument("--db-dir", type=Path, default=CHROMA_DIR, help="Índice de runbooks (por defecto chroma_db/)")
    parser.add_argument("--historial", action="store_true", help="Muestra el estado guardado del hilo y termina")
    parser.add_argument("--reanudar", action="store_true", help="Reanuda la consulta interrumpida del hilo")
    parser.add_argument("--grafo", action="store_true", help="Imprime el diagrama Mermaid del grafo y termina")
    parser.add_argument("--traza", type=Path, help="Guarda la traza (o el historial) en este archivo JSON")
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
    print(f"[hilo {traza['thread_id']}] consulta {traza['consulta_id']}: {traza['consulta']}")
    for paso in traza["pasos"]:
        linea = f"  {paso['paso']:>2}. {paso['nodo']}"
        if d := paso.get("decision"):
            linea += f" -> {d['destino']}: {d['motivo']}" + (f" [regla: {d['regla']}]" if d.get("regla") else "")
        elif paso["aportes"]:
            linea += f": {paso['aportes'][-1]['estado']} | {paso['aportes'][-1]['resumen']}"
        print(linea)
        for c in paso.get("investigacion", {}).get("llamadas", []) + paso.get("diagnostico", {}).get("llamadas", []):
            print(f"       {c['herramienta']} {json.dumps(c['argumentos'], ensure_ascii=False)[:100]} -> {c['estado']}")
    r = traza["resultado"]
    print(f"\n{traza['respuesta']}\n")
    fuentes = ", ".join(r.get("fuentes", []) + r.get("incidentes", [])) or "ninguna"
    print(f"resultado: {r['tipo']} ({r.get('causa')}) | fuentes: {fuentes}")
    agentes = ", ".join(f"{k} {v}" for k, v in sorted(traza["llamadas_por_agente"].items()))
    print(
        f"llamadas al LLM: {traza['llamadas_llm']} ({agentes}) | tokens: {traza['tokens_entrada']} entrada, "
        f"{traza['tokens_salida']} salida"
    )


def _modelo_sin_credenciales() -> BaseChatModel:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class SinModelo(FakeMessagesListChatModel):
        """Solo para compilar y dibujar el grafo, sin credenciales."""

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

    return SinModelo(responses=[])


def mostrar_grafo() -> str:
    tools = build_tools(Retriever(LocalEmbeddings()), {})
    return build_graph(_modelo_sin_credenciales(), tools).get_graph().draw_mermaid()


async def historial(args: argparse.Namespace) -> dict[str, Any]:
    if not args.memoria.is_file():
        raise InvalidInputError(f"No existe el archivo de memoria {args.memoria.name}")
    tools = build_tools(Retriever(LocalEmbeddings()), {})
    async with abrir_checkpointer(args.memoria) as checkpointer:
        grafo = build_graph(_modelo_sin_credenciales(), tools, checkpointer)
        return await leer_hilo(grafo, args.thread)


async def run(
    args: argparse.Namespace, modelo: BaseChatModel | None = None, retriever: FragmentRetriever | None = None
) -> int:
    contador = ContadorPorAgente(args.max_llamadas)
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
            traza = await historial(args)
            print(json.dumps(traza, ensure_ascii=False, indent=2))
            if args.traza:
                _guardar(args.traza, {"ejecucion": ejecucion, **traza})
            return 0
        if not args.reanudar and (not args.pregunta or not args.pregunta.strip()):
            raise InvalidInputError("Falta la consulta (o --historial / --reanudar / --grafo)")
        if modelo is None:
            config = load_config(args.provider, args.model)
            modelo, secret = build_chat_model(config), config.api_key.get_secret_value()
            ejecucion |= {"proveedor": config.provider, "modelo": config.model}
        tools = build_tools(
            retriever or Retriever(LocalEmbeddings(), db_dir=args.db_dir, top_k=MAX_FRAGMENTOS), cargar_incidentes()
        )
        async with abrir_checkpointer(args.memoria) as checkpointer:
            grafo = build_graph(
                modelo, tools, checkpointer, secret=secret, solicitudes_restantes=lambda: contador.restantes
            )
            orquestador = Orquestador(grafo, recursion_limit=args.max_pasos, secret=secret, callbacks=[contador])
            traza = await orquestador.consultar(args.pregunta, args.thread, reanudar=args.reanudar)
    except (ConfigurationError, InvalidInputError, KnowledgeBaseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        # La traza parcial (pasos, eventos, decisiones, aportes y el cierre) viaja con la excepción.
        parcial = getattr(exc, "traza", None) or {"thread_id": args.thread, "consulta": args.pregunta}
        traza = {**parcial, "error": type(exc).__name__}
    consumo = {
        "llamadas_llm": contador.llamadas,
        "llamadas_por_agente": dict(contador.por_agente),
        "tokens_entrada": contador.tokens_entrada,
        "tokens_salida": contador.tokens_salida,
    }
    traza = {"ejecucion": ejecucion, **traza, **consumo}
    if args.traza:
        _guardar(args.traza, traza)
    if "error" in traza:
        return 1
    imprimir_traza(traza)
    return 0


def _guardar(ruta: Path, datos: dict[str, Any]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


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
        print(mostrar_grafo())
        return 0
    return asyncio.run(run(args, modelo, retriever))


if __name__ == "__main__":
    sys.exit(main())
