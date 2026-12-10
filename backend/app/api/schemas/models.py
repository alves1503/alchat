from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.api.schemas.common import ORMModel


class RegisteredModelOut(ORMModel):
    id: int
    key: str
    display_name: str
    provider: str
    kind: str
    source: str
    revision: str | None
    base_model_id: int | None
    path: str | None
    license: str | None
    parameters: dict[str, Any]
    description: str | None
    created_at: datetime
    is_active: bool = False


class ModelStatusOut(BaseModel):
    status: str
    model_key: str | None
    loading_model_key: str | None
    loading_elapsed_s: float | None
    provider: str | None
    generating: bool
    error: str | None
    info: dict[str, Any] | None
    default_provider: str


class ModelsOut(BaseModel):
    models: list[RegisteredModelOut]
    status: ModelStatusOut


class LoadModelIn(BaseModel):
    key: str = Field(..., min_length=1, max_length=128)
