"""Consultas de conversas e mensagens."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.infrastructure.database.models import Conversation, Message
from app.repositories.base import paginate


def list_conversations(session: Session, user_id: int, page: int, page_size: int, query: str | None = None) -> tuple[list[Any], int]:
    msg_count = (
        select(Message.conversation_id, func.count(Message.id).label("n"))
        .group_by(Message.conversation_id)
        .subquery()
    )
    stmt = (
        select(Conversation, func.coalesce(msg_count.c.n, 0))
        .outerjoin(msg_count, msg_count.c.conversation_id == Conversation.id)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id)
    )
    if query:
        stmt = stmt.where(Conversation.title.ilike(f"%{query}%"))
    total = session.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    rows = session.execute(stmt.limit(page_size).offset((page - 1) * page_size)).all()
    return [(conv, int(n)) for conv, n in rows], int(total)


def list_messages(session: Session, conversation_id: str, limit: int, before_id: int | None) -> tuple[list[Message], bool]:
    """Paginação por cursor: as `limit` mensagens anteriores a `before_id`, em ordem cronológica.

    Cursor (em vez de OFFSET) é estável enquanto novas mensagens chegam e eficiente com o índice
    (conversation_id, id).
    """
    stmt = select(Message).where(Message.conversation_id == conversation_id)
    if before_id is not None:
        stmt = stmt.where(Message.id < before_id)
    rows = list(session.scalars(stmt.order_by(Message.id.desc()).limit(limit + 1)))
    has_more = len(rows) > limit
    return list(reversed(rows[:limit])), has_more


def mark_stale_streaming_as_interrupted(session: Session) -> int:
    """Mensagens 'streaming' de uma execução anterior (ex.: backend reiniciado) viram 'interrupted'."""
    result = session.execute(update(Message).where(Message.status == "streaming").values(status="interrupted"))
    return result.rowcount or 0


__all__ = ["list_conversations", "list_messages", "mark_stale_streaming_as_interrupted", "paginate"]
