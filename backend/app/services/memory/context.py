"""Memória de conversa e gerenciamento da janela de contexto (Aulas 11 e 34).

O modelo não "lembra" de nada entre chamadas: a cada pergunta reenviamos o histórico. Como a janela de
contexto é finita (e o custo cresce com ela), o ContextManager decide o que cabe:

    orçamento = context_window − max_new_tokens          (espaço reservado para a resposta)
    sempre entram: system prompt (+ trechos do RAG) e a pergunta atual
    o histórico entra do mais recente para o mais antigo enquanto couber

Mensagens antigas que não cabem são descartadas inteiras (truncar no meio de uma mensagem confunde o modelo).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.entities import ChatMessage, GenerationParams, RetrievedChunk
from app.infrastructure.database.models import Message

DEFAULT_SYSTEM_PROMPT = (
    "Você é o ALCHAT, um assistente de IA executado localmente. Responda em português do Brasil, "
    "de forma clara e objetiva, a menos que o usuário peça outro idioma."
)

RAG_INSTRUCTIONS = (
    "Use os trechos de documentos abaixo como fonte principal. Cite a fonte entre colchetes, por exemplo [1]. "
    "Se a resposta não estiver nos trechos, diga que não encontrou a informação nos documentos."
)


class DbConversationMemory:
    """Histórico recente lido do MySQL (somente mensagens concluídas ou interrompidas, sem erros)."""

    def __init__(self, session: Session, max_messages: int = 40) -> None:
        self._session = session
        self._max = max_messages

    def history(self, conversation_id: str, before_id: int | None = None) -> list[ChatMessage]:
        stmt = select(Message).where(
            Message.conversation_id == conversation_id,
            Message.status.in_(("complete", "interrupted")),
            Message.role.in_(("user", "assistant")),
            Message.content != "",
        )
        if before_id is not None:
            stmt = stmt.where(Message.id < before_id)
        rows = list(self._session.scalars(stmt.order_by(Message.id.desc()).limit(self._max)))
        # O raciocínio (<think>) NÃO volta para o histórico — recomendação do model card do Qwen3.
        return [ChatMessage(role=m.role, content=m.content) for m in reversed(rows)]  # type: ignore[arg-type]


def format_sources(chunks: Sequence[RetrievedChunk]) -> str:
    parts = [f"[{i}] ({c.filename}, trecho {c.chunk_index + 1})\n{c.text.strip()}" for i, c in enumerate(chunks, start=1)]
    return "\n\n".join(parts)


class TokenBudgetContextManager:
    def __init__(self, count_tokens: Callable[[Sequence[ChatMessage], bool], int]) -> None:
        self._count = count_tokens
        self.used_sources: list[RetrievedChunk] = []
        self.prompt_tokens: int | None = None

    def build(
        self,
        system_prompt: str | None,
        history: Sequence[ChatMessage],
        user_message: str,
        params: GenerationParams,
        retrieved: Sequence[RetrievedChunk] = (),
    ) -> list[ChatMessage]:
        base_system = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
        tail = [ChatMessage("user", user_message)]
        budget = params.context_window - params.max_new_tokens
        sources = list(retrieved)

        while True:
            system = base_system
            if sources:
                system = f"{system}\n\n{RAG_INSTRUCTIONS}\n\n{format_sources(sources)}"
            head = [ChatMessage("system", system)] if system else []
            base_tokens = self._count(head + tail, params.enable_thinking)
            if base_tokens <= budget:
                break
            if sources:  # nem o essencial cabe: descarta o trecho de RAG menos relevante e tenta de novo
                sources.pop()
                continue
            raise ValueError(
                f"A mensagem ocupa {base_tokens} tokens e o orçamento é {budget} "
                f"(context_window {params.context_window} − max_new_tokens {params.max_new_tokens})."
            )
        self.used_sources = sources

        # Adiciona histórico do mais novo para o mais antigo enquanto couber.
        kept: list[ChatMessage] = []
        total = base_tokens
        for msg in reversed(history):
            candidate_tokens = self._count(head + [msg, *kept] + tail, params.enable_thinking)
            if candidate_tokens > budget:
                break
            kept.insert(0, msg)
            total = candidate_tokens
        # Não começar o histórico com uma resposta órfã do assistente.
        while kept and kept[0].role == "assistant":
            kept.pop(0)
        self.prompt_tokens = total
        return head + kept + tail
