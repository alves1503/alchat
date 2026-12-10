"""Orquestração do chat (Aula 22).

Divisão de responsabilidades:
- `prepare()` roda na requisição HTTP: valida, persiste a pergunta, monta o contexto (histórico + RAG).
- `generate()` roda numa thread: consome o provedor token a token, repassa eventos via callback e, ao
  final — inclusive se o cliente desconectar —, persiste a resposta e a métrica de inferência.

Assim a persistência não depende da conexão HTTP continuar aberta.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationFailed
from app.core.logging import get_logger
from app.domain.entities import ChatMessage, GenerationParams, RetrievedChunk, StreamEvent
from app.infrastructure.database.models import Conversation, InferenceLog, Message, User, utcnow
from app.infrastructure.database.session import session_scope
from app.services.inference.manager import InferenceManager
from app.services.inference.params import validate_params
from app.services.memory.context import DbConversationMemory, TokenBudgetContextManager
from app.services.rag.service import RagService

log = get_logger(__name__)
EmitFn = Callable[[StreamEvent], None]


@dataclass(slots=True)
class ChatRequest:
    content: str
    params: GenerationParams
    conversation_id: str | None = None
    system_prompt: str | None = None
    use_rag: bool = False
    rag_top_k: int = 4
    rag_score_threshold: float = 0.35


@dataclass(slots=True)
class PreparedChat:
    conversation_id: str
    conversation_title: str
    user_message_id: int
    assistant_message_id: int
    messages: list[ChatMessage]
    params: GenerationParams
    model_key: str
    provider: str
    prompt_tokens: int | None
    sources: list[RetrievedChunk] = field(default_factory=list)

    def sources_payload(self) -> list[dict[str, Any]]:
        return [asdict(s) for s in self.sources]


def default_user_id(session: Session) -> int:
    user = session.scalar(select(User).where(User.username == "local"))
    if user is None:
        user = User(username="local", display_name="Usuário local")
        session.add(user)
        session.flush()
    return user.id


def make_title(text: str) -> str:
    first_line = text.strip().splitlines()[0] if text.strip() else "Nova conversa"
    return (first_line[:57] + "...") if len(first_line) > 60 else first_line


class ChatService:
    def __init__(self, settings: Settings, manager: InferenceManager, rag: RagService | None) -> None:
        self._settings = settings
        self._manager = manager
        self._rag = rag

    def prepare(self, session: Session, req: ChatRequest) -> PreparedChat:
        if not req.content.strip():
            raise ValidationFailed("A mensagem não pode ser vazia.")
        provider = self._manager.provider  # lança ModelNotLoadedError se nada estiver carregado
        spec = self._manager.spec
        assert spec is not None
        params = validate_params(req.params, self._settings, spec.max_context)

        if req.conversation_id:
            conversation = session.get(Conversation, req.conversation_id)
            if conversation is None:
                raise NotFoundError(f"Conversa '{req.conversation_id}' não encontrada.")
        else:
            conversation = Conversation(user_id=default_user_id(session), title="Nova conversa")
            session.add(conversation)
            session.flush()
        if conversation.title == "Nova conversa":
            conversation.title = make_title(req.content)
        conversation.model_key = spec.key

        history = DbConversationMemory(session).history(conversation.id)
        retrieved: list[RetrievedChunk] = []
        if req.use_rag:
            if self._rag is None:
                raise ValidationFailed("RAG indisponível nesta instância.")
            retrieved = self._rag.search(req.content, req.rag_top_k, req.rag_score_threshold)

        ctx = TokenBudgetContextManager(provider.count_tokens)
        try:
            messages = ctx.build(req.system_prompt, history, req.content, params, retrieved)
        except ValueError as exc:
            raise ValidationFailed(str(exc)) from exc

        user_msg = Message(conversation_id=conversation.id, role="user", content=req.content)
        assistant_msg = Message(
            conversation_id=conversation.id,
            role="assistant",
            content="",
            status="streaming",
            model_key=spec.key,
            meta={
                "sources": [asdict(s) for s in ctx.used_sources],
                "params": asdict(params),
                "history_messages_used": len(messages) - 2,
            },
        )
        session.add_all([user_msg, assistant_msg])
        conversation.updated_at = utcnow()
        session.flush()
        return PreparedChat(
            conversation_id=conversation.id,
            conversation_title=conversation.title,
            user_message_id=user_msg.id,
            assistant_message_id=assistant_msg.id,
            messages=messages,
            params=params,
            model_key=spec.key,
            provider=spec.provider,
            prompt_tokens=ctx.prompt_tokens,
            sources=ctx.used_sources,
        )

    def generate(self, prepared: PreparedChat, cancel_event: threading.Event, emit: EmitFn) -> dict[str, Any]:
        started = time.perf_counter()
        ttft: float | None = None
        answer: list[str] = []
        thinking: list[str] = []
        usage: dict[str, Any] = {}
        status, error = "complete", None
        try:
            with self._manager.generation_slot() as provider:
                for event in provider.stream_chat(prepared.messages, prepared.params, cancel_event):
                    if event.kind in ("token", "thinking") and ttft is None:
                        ttft = time.perf_counter() - started
                    if event.kind == "token":
                        answer.append(event.text)
                    elif event.kind == "thinking":
                        thinking.append(event.text)
                    elif event.kind == "done":
                        usage = {
                            "prompt_tokens": event.prompt_tokens,
                            "completion_tokens": event.completion_tokens,
                            "finish_reason": event.finish_reason,
                        }
                    emit(event)
            if cancel_event.is_set():
                status = "interrupted"
        except Exception as exc:  # noqa: BLE001 — registrado e devolvido ao cliente como evento de erro
            log.exception("generation_failed", extra={"fields": {"conversation_id": prepared.conversation_id}})
            status, error = "error", f"{type(exc).__name__}: {exc}"

        latency = time.perf_counter() - started
        completion_tokens = usage.get("completion_tokens")
        gen_time = latency - (ttft or 0)
        tps = round(completion_tokens / gen_time, 2) if completion_tokens and gen_time > 0 else None
        summary = {
            "status": status,
            "error": error,
            "usage": usage,
            "latency_ms": int(latency * 1000),
            "ttft_ms": int(ttft * 1000) if ttft is not None else None,
            "tokens_per_second": tps,
        }
        self._persist(prepared, "".join(answer), "".join(thinking) or None, summary)
        return summary

    def _persist(self, prepared: PreparedChat, content: str, thinking: str | None, summary: dict[str, Any]) -> None:
        usage = summary["usage"]
        with session_scope() as session:
            msg = session.get(Message, prepared.assistant_message_id)
            if msg is not None:
                msg.content = content
                msg.thinking = thinking
                msg.status = summary["status"]
                msg.prompt_tokens = usage.get("prompt_tokens") or prepared.prompt_tokens
                msg.completion_tokens = usage.get("completion_tokens")
                msg.latency_ms = summary["latency_ms"]
                msg.meta = {**(msg.meta or {}), "ttft_ms": summary["ttft_ms"], "tokens_per_second": summary["tokens_per_second"],
                            "finish_reason": usage.get("finish_reason"), "error": summary["error"]}
            conv = session.get(Conversation, prepared.conversation_id)
            if conv is not None:
                conv.updated_at = utcnow()
            session.add(
                InferenceLog(
                    conversation_id=prepared.conversation_id,
                    model_key=prepared.model_key,
                    provider=prepared.provider,
                    status=summary["status"],
                    prompt_tokens=usage.get("prompt_tokens") or prepared.prompt_tokens,
                    completion_tokens=usage.get("completion_tokens"),
                    latency_ms=summary["latency_ms"],
                    ttft_ms=summary["ttft_ms"],
                    tokens_per_second=summary["tokens_per_second"],
                    params=asdict(prepared.params),
                    used_rag=bool(prepared.sources),
                )
            )
