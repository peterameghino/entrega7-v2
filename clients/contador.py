"""Contador de solicitudes y tokens de los chat models de LangChain, compartido por las verificaciones y el agente."""

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult


class Contador(BaseCallbackHandler):
    """Cuenta las llamadas reales al modelo y sus tokens, sin guardar ningún contenido."""

    def __init__(self) -> None:
        self.llamadas = 0
        self.tokens_entrada = 0
        self.tokens_salida = 0

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        self.llamadas += 1

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                self.tokens_entrada += usage.get("input_tokens", 0)
                self.tokens_salida += usage.get("output_tokens", 0)
