from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.api.schemas.chat import ConversationCreateIn, ConversationDetailOut, ConversationOut, ConversationUpdateIn, MessageOut
from app.api.schemas.common import Page
from app.infrastructure.database.models import Conversation
from app.infrastructure.database.session import get_db
from app.repositories.base import audit, get_or_404
from app.repositories.conversations import list_conversations, list_messages
from app.services.chat.service import default_user_id

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("", response_model=Page[ConversationOut])
def get_conversations(
    page: int = Query(1, ge=1),
    page_size: int = Query(30, ge=1, le=100),
    q: str | None = Query(None, max_length=100),
    db: Session = Depends(get_db),
):
    rows, total = list_conversations(db, default_user_id(db), page, page_size, q)
    items = [ConversationOut.model_validate(c).model_copy(update={"message_count": n}) for c, n in rows]
    return Page(items=items, total=total, page=page, page_size=page_size)


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(body: ConversationCreateIn, db: Session = Depends(get_db)):
    conv = Conversation(user_id=default_user_id(db), title=body.title, settings=body.settings)
    db.add(conv)
    db.flush()
    return conv


@router.get("/{conversation_id}", response_model=ConversationDetailOut)
def get_conversation(
    conversation_id: str,
    limit: int = Query(50, ge=1, le=200),
    before_id: int | None = Query(None, ge=1, description="Cursor: mensagens anteriores a este ID."),
    db: Session = Depends(get_db),
):
    conv = get_or_404(db, Conversation, conversation_id, "Conversa")
    messages, has_more = list_messages(db, conv.id, limit, before_id)
    base = ConversationOut.model_validate(conv)
    return ConversationDetailOut(
        **base.model_dump(), messages=[MessageOut.model_validate(m) for m in messages], has_more=has_more
    )


@router.patch("/{conversation_id}", response_model=ConversationOut)
def update_conversation(conversation_id: str, body: ConversationUpdateIn, db: Session = Depends(get_db)):
    conv = get_or_404(db, Conversation, conversation_id, "Conversa")
    if body.title is not None:
        conv.title = body.title.strip()
    if body.settings is not None:
        conv.settings = body.settings
    db.flush()
    return conv


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: str, db: Session = Depends(get_db)):
    conv = get_or_404(db, Conversation, conversation_id, "Conversa")
    # ON DELETE CASCADE remove as mensagens no banco; o audit log guarda só metadados.
    audit(db, "conversation.delete", "conversation", conv.id)
    db.delete(conv)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
