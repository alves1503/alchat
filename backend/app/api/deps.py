"""Estado da aplicação e dependências FastAPI.

`AppState` é criado uma vez no `lifespan` e guardado em `app.state.alchat`. Rotas obtêm serviços via
`Depends(get_state)`. Em testes, basta montar um AppState com provedores falsos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import Request
from redis import Redis

from app.core.config import Settings
from app.infrastructure.qdrant.store import QdrantVectorStore
from app.services.chat.service import ChatService
from app.services.datasets.service import DatasetService
from app.services.evaluation.service import EvaluationService
from app.services.inference.manager import InferenceManager
from app.services.models.service import ModelService
from app.services.rag.service import RagService
from app.services.training.service import TrainingService


@dataclass
class AppState:
    settings: Settings
    redis: Redis | None
    manager: InferenceManager
    models: ModelService
    chat: ChatService
    rag: RagService
    vector_store: QdrantVectorStore | Any
    embeddings: Any
    datasets: DatasetService
    training: TrainingService
    evaluations: EvaluationService
    ollama: Any = None


def get_state(request: Request) -> AppState:
    return request.app.state.alchat
