from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.api.schemas.common import ORMModel


class GenerationParamsIn(BaseModel):
    """Limites de validação gerais; os limites que dependem do modelo são checados no serviço."""

    temperature: float = Field(0.7, ge=0.0, le=2.0, description="0 = greedy (determinístico).")
    top_p: float = Field(0.8, gt=0.0, le=1.0)
    top_k: int = Field(20, ge=0, le=200, description="0 desativa o filtro top-k.")
    max_new_tokens: int = Field(512, ge=1, le=8192)
    repetition_penalty: float = Field(1.05, ge=1.0, le=2.0)
    context_window: int = Field(4096, ge=256, le=32768)
    enable_thinking: bool = False
    seed: int | None = Field(None, ge=0)


class ChatCompletionIn(BaseModel):
    conversation_id: str | None = None
    content: str = Field(..., min_length=1, max_length=32_000)
    params: GenerationParamsIn = Field(default_factory=GenerationParamsIn)
    system_prompt: str | None = Field(None, max_length=8000)
    use_rag: bool = False
    rag_top_k: int = Field(4, ge=1, le=20)
    rag_score_threshold: float = Field(0.35, ge=0.0, le=1.0)
    stream: bool = True


class ChatCompletionOut(BaseModel):
    conversation_id: str
    message_id: int
    content: str
    thinking: str | None
    status: str
    usage: dict[str, Any]
    latency_ms: int
    ttft_ms: int | None
    tokens_per_second: float | None
    sources: list[dict[str, Any]]


class MessageOut(ORMModel):
    id: int
    role: str
    content: str
    thinking: str | None
    status: str
    model_key: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int | None
    meta: dict[str, Any]
    created_at: datetime


class ConversationOut(ORMModel):
    id: str
    title: str
    model_key: str | None
    settings: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetailOut(ConversationOut):
    messages: list[MessageOut]
    has_more: bool


class ConversationCreateIn(BaseModel):
    title: str = Field("Nova conversa", min_length=1, max_length=200)
    settings: dict[str, Any] = Field(default_factory=dict)


class ConversationUpdateIn(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=200)
    settings: dict[str, Any] | None = None


SortOrder = Literal["asc", "desc"]
