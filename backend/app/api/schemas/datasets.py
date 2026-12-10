from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.api.schemas.common import ORMModel


class DatasetCreateIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=128, pattern=r"^[\w .\-]+$")
    description: str | None = Field(None, max_length=2000)
    source: str = Field("manual", max_length=255, description="Origem dos dados (ex.: 'manual', URL, autor).")
    license: str | None = Field(None, max_length=64)


class DatasetVersionOut(ORMModel):
    id: int
    version: int
    record_count: int
    train_count: int
    val_count: int
    validation_ratio: float
    seed: int
    checksum: str
    notes: str | None
    created_at: datetime


class DatasetOut(ORMModel):
    id: str
    name: str
    description: str | None
    source: str
    license: str | None
    created_at: datetime
    updated_at: datetime
    stats: dict[str, int] = Field(default_factory=dict)
    versions: list[DatasetVersionOut] = Field(default_factory=list)


class ChatTurn(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., max_length=20_000)


class RecordIn(BaseModel):
    messages: list[ChatTurn] = Field(..., min_length=1, max_length=100)


class RecordOut(ORMModel):
    id: int
    messages: list[Any]
    source: str | None
    is_valid: bool
    validation_errors: list[Any]
    created_at: datetime
    updated_at: datetime


class VersionCreateIn(BaseModel):
    validation_ratio: float = Field(0.1, ge=0.0, le=0.5)
    seed: int = Field(42, ge=0)
    notes: str | None = Field(None, max_length=2000)


class ImportResultOut(BaseModel):
    imported: int
    valid: int
    invalid: int
    errors: list[dict[str, Any]]
