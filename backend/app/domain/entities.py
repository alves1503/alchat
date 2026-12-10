"""Entidades de domínio: estruturas que circulam entre camadas sem depender de ORM ou HTTP."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(slots=True)
class GenerationParams:
    """Parâmetros de amostragem. Ver Aula 06 para a matemática de cada um."""

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_new_tokens: int = 512
    repetition_penalty: float = 1.05
    context_window: int = 4096
    enable_thinking: bool = False
    seed: int | None = None


@dataclass(slots=True)
class StreamEvent:
    """Evento emitido por um provedor durante a geração."""

    kind: Literal["token", "thinking", "done"]
    text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


class ModelStatus(StrEnum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


@dataclass(slots=True)
class LoadedModelInfo:
    key: str
    provider: str
    source: str
    status: ModelStatus
    adapter_key: str | None = None
    memory_bytes: int | None = None
    load_seconds: float | None = None
    error: str | None = None
    details: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float
