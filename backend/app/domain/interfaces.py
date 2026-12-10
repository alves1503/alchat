"""Contratos (Protocols) entre camadas.

Usamos `typing.Protocol` (tipagem estrutural): qualquer classe com os métodos certos satisfaz o contrato,
sem herança obrigatória. É assim que Transformers e Ollama ficam intercambiáveis no chat, e é aqui que
nascem as peças da futura arquitetura de agentes (Aulas 31–35).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from typing import Any, Protocol, runtime_checkable

from app.domain.entities import ChatMessage, GenerationParams, LoadedModelInfo, RetrievedChunk, StreamEvent


@runtime_checkable
class ModelProvider(Protocol):
    """Executa um modelo de linguagem. Implementações: TransformersProvider, OllamaProvider."""

    name: str

    def load(self, model_key: str, source: str, adapter_path: str | None = None) -> LoadedModelInfo: ...

    def unload(self) -> None: ...

    def info(self) -> LoadedModelInfo | None: ...

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        cancel_event: threading.Event,
    ) -> Iterator[StreamEvent]:
        """Gera tokens de forma síncrona (bloqueante). A API consome em thread separada."""
        ...

    def count_tokens(self, messages: Sequence[ChatMessage], enable_thinking: bool = False) -> int: ...


class EmbeddingProvider(Protocol):
    model_name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def ensure_collection(self, dimension: int) -> None: ...

    def upsert(self, ids: Sequence[str], vectors: Sequence[Sequence[float]], payloads: Sequence[dict[str, Any]]) -> None: ...

    def search(self, vector: Sequence[float], top_k: int, score_threshold: float) -> list[RetrievedChunk]: ...

    def delete_document(self, document_id: str) -> None: ...


# --------------------------------------------------------------------------- memória e contexto


class ConversationMemory(Protocol):
    """Memória de curto prazo: o histórico recente de uma conversa."""

    def history(self, conversation_id: str) -> list[ChatMessage]: ...


class LongTermMemory(Protocol):
    """Memória de longo prazo (fatos persistentes entre conversas).

    Preparada para evolução: uma implementação natural usa o mesmo Qdrant com uma coleção própria,
    gravando fatos extraídos das conversas e recuperando-os por similaridade (Aula 34).
    """

    def remember(self, user_id: int, text: str, metadata: dict[str, Any] | None = None) -> str: ...

    def recall(self, user_id: int, query: str, top_k: int = 5) -> list[str]: ...

    def forget(self, user_id: int, memory_id: str) -> None: ...


class ContextManager(Protocol):
    """Decide o que entra na janela de contexto: system prompt, memória, RAG, histórico."""

    def build(
        self,
        system_prompt: str | None,
        history: Sequence[ChatMessage],
        user_message: str,
        params: GenerationParams,
        retrieved: Sequence[RetrievedChunk] = (),
    ) -> list[ChatMessage]: ...


# --------------------------------------------------------------------------- ferramentas e agentes


class Tool(Protocol):
    """Uma ferramenta que um agente pode chamar (function calling, Aula 32)."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema dos argumentos

    def run(self, **kwargs: Any) -> str: ...


class AgentExecutor(Protocol):
    """Laço de agente: pensar → escolher ferramenta → observar → repetir até responder (Aula 31)."""

    def run(self, goal: str, max_steps: int = 5) -> str: ...
