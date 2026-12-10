"""App factory do ALCHAT.

`create_app()` recebe opcionalmente um `AppState` pronto (usado pelos testes). Em produção o estado é
montado no `lifespan`: conexão com Redis, provedores de inferência, serviços.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.deps import AppState
from app.api.routes import chat, conversations, datasets, models, rag, system, training
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.infrastructure.database.seed import seed
from app.infrastructure.database.session import init_engine, session_scope
from app.repositories.conversations import mark_stale_streaming_as_interrupted

log = get_logger(__name__)


def build_state(settings: Settings) -> AppState:
    from app.infrastructure.ollama.provider import OllamaProvider
    from app.infrastructure.qdrant.store import QdrantVectorStore
    from app.infrastructure.redis.client import get_redis
    from app.infrastructure.transformers.provider import TransformersProvider
    from app.services.chat.service import ChatService
    from app.services.datasets.service import DatasetService
    from app.services.embeddings.service import SentenceTransformerEmbeddings
    from app.services.evaluation.service import EvaluationService
    from app.services.inference.manager import InferenceManager
    from app.services.models.service import ModelService
    from app.services.rag.service import RagService
    from app.services.training.service import TrainingService

    redis = get_redis()
    ollama = OllamaProvider(settings)
    manager = InferenceManager(settings, {"transformers": TransformersProvider(settings), "ollama": ollama})
    embeddings = SentenceTransformerEmbeddings(settings)
    store = QdrantVectorStore(settings.qdrant_url, settings.qdrant_collection)
    rag_service = RagService(settings, embeddings, store)
    return AppState(
        settings=settings,
        redis=redis,
        manager=manager,
        models=ModelService(settings, manager),
        chat=ChatService(settings, manager, rag_service),
        rag=rag_service,
        vector_store=store,
        embeddings=embeddings,
        datasets=DatasetService(settings),
        training=TrainingService(redis),
        evaluations=EvaluationService(settings, redis),
        ollama=ollama,
    )


def create_app(state: AppState | None = None) -> FastAPI:
    settings = state.settings if state else get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if state is None:
            init_engine()
            with session_scope() as s:
                seed(s)
                stale = mark_stale_streaming_as_interrupted(s)
                if stale:
                    log.info("stale_messages_marked", extra={"fields": {"count": stale}})
            app.state.alchat = build_state(settings)
            for d in (settings.uploads_dir, settings.datasets_dir, settings.adapters_dir, settings.checkpoints_dir):
                d.mkdir(parents=True, exist_ok=True)
            if settings.autoload_model:
                from app.infrastructure.database.session import session_factory

                with session_factory()() as s:
                    app.state.alchat.models.load(s, settings.default_model_key)
                    s.commit()
        else:
            app.state.alchat = state
        app.state.redis = app.state.alchat.redis
        log.info("startup_complete", extra={"fields": {"provider": settings.inference_provider}})
        yield
        app.state.alchat.manager.unload()

    app = FastAPI(
        title="ALCHAT API",
        version="0.1.0",
        description="Laboratório pessoal de LLMs: chat, modelos, datasets, treino LoRA, avaliação e RAG.",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/api/v1/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
    register_exception_handlers(app)

    api = APIRouter(prefix="/api/v1")
    for module in (chat, conversations, models, datasets, training, rag, system):
        api.include_router(module.router)
    app.include_router(api)
    return app


app = create_app()
