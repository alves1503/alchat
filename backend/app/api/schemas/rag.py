from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.api.schemas.common import ORMModel


class RagDocumentOut(ORMModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    status: str
    chunk_count: int | None
    char_count: int | None
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    error: str | None
    created_at: datetime


class RagSearchIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(4, ge=1, le=20)
    score_threshold: float = Field(0.35, ge=0.0, le=1.0)


class RetrievedChunkOut(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float
