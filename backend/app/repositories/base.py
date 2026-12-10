"""Utilidades comuns aos repositórios."""

from __future__ import annotations

from typing import Any, TypeVar

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.infrastructure.database.models import AuditLog, Base

T = TypeVar("T", bound=Base)


def get_or_404(session: Session, model: type[T], ident: Any, label: str | None = None) -> T:
    obj = session.get(model, ident)
    if obj is None:
        raise NotFoundError(f"{label or model.__name__} '{ident}' não encontrado.")
    return obj


def paginate(session: Session, stmt: Select[Any], page: int, page_size: int) -> tuple[list[Any], int]:
    total = session.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    items = list(session.scalars(stmt.limit(page_size).offset((page - 1) * page_size)))
    return items, int(total)


def audit(session: Session, action: str, entity: str, entity_id: str | int | None = None, **details: Any) -> None:
    session.add(AuditLog(action=action, entity=entity, entity_id=str(entity_id) if entity_id is not None else None, details=details))
