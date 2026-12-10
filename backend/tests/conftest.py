"""Fixtures de teste.

IMPORTANTE: `EchoTestProvider` é um provedor FALSO, usado somente nos testes automatizados para exercitar
o fluxo HTTP/SSE/persistência sem carregar um modelo de 1,5 GB. Ele nunca é registrado na aplicação real.
A geração real é coberta pelos testes em `tests/integration/` (marcados com `integration`).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

os.environ.setdefault("ENVIRONMENT", "test")
os.environ["ADMIN_API_KEY"] = "test-key"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["LOG_JSON"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from app.api.deps import AppState  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.domain.entities import ChatMessage, GenerationParams, LoadedModelInfo, ModelStatus, RetrievedChunk, StreamEvent  # noqa: E402
from app.infrastructure.database.models import Base  # noqa: E402
from app.infrastructure.database.seed import seed  # noqa: E402
from app.infrastructure.database.session import init_engine, session_scope  # noqa: E402

ADMIN = {"X-API-Key": "test-key"}


class EchoTestProvider:
    """Provedor de TESTE: devolve um texto determinístico derivado da pergunta, palavra por palavra."""

    name = "transformers"

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self._info: LoadedModelInfo | None = None
        self.last_messages: list[ChatMessage] = []

    def load(self, model_key: str, source: str, adapter_path: str | None = None) -> LoadedModelInfo:
        self._info = LoadedModelInfo(key=model_key, provider=self.name, source=source, status=ModelStatus.LOADED)
        return self._info

    def unload(self) -> None:
        self._info = None

    def info(self) -> LoadedModelInfo | None:
        return self._info

    def count_tokens(self, messages: Sequence[ChatMessage], enable_thinking: bool = False) -> int:
        return sum(len(m.content.split()) + 4 for m in messages)

    def stream_chat(self, messages: Sequence[ChatMessage], params: GenerationParams, cancel_event: threading.Event) -> Iterator[StreamEvent]:
        self.last_messages = list(messages)
        words = f"[teste] recebi: {messages[-1].content}".split()
        produced = 0
        if params.enable_thinking:
            yield StreamEvent(kind="thinking", text="pensando...")
        for w in words[: params.max_new_tokens]:
            if cancel_event.is_set():
                break
            if self.delay:
                time.sleep(self.delay)
            produced += 1
            yield StreamEvent(kind="token", text=w + " ")
        yield StreamEvent(kind="done", prompt_tokens=self.count_tokens(messages), completion_tokens=produced,
                          finish_reason="cancelled" if cancel_event.is_set() else "stop")


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.points: dict[str, tuple[list[float], dict]] = {}

    def healthy(self) -> bool:
        return True

    def count(self) -> int:
        return len(self.points)

    def ensure_collection(self, dimension: int) -> None:
        pass

    def upsert(self, ids, vectors, payloads) -> None:  # noqa: ANN001
        for i, v, p in zip(ids, vectors, payloads, strict=True):
            self.points[i] = (list(v), p)

    def search(self, vector, top_k: int, score_threshold: float) -> list[RetrievedChunk]:  # noqa: ANN001
        scored = []
        for v, p in self.points.values():
            score = sum(a * b for a, b in zip(vector, v, strict=True))
            if score >= score_threshold:
                scored.append(RetrievedChunk(p["document_id"], p["filename"], p["chunk_index"], p["text"], score))
        return sorted(scored, key=lambda c: c.score, reverse=True)[:top_k]

    def delete_document(self, document_id: str) -> None:
        self.points = {k: v for k, v in self.points.items() if v[1]["document_id"] != document_id}


class BagOfWordsTestEmbeddings:
    """Embeddings de TESTE (hash de palavras, normalizado) — só para exercitar o pipeline de RAG."""

    model_name = "test-bow"
    dimension = 64

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dimension
            for w in t.lower().split():
                v[hash(w.strip(".,!?")) % self.dimension] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    prompt_sets = Path(__file__).resolve().parents[2] / "training" / "evaluations" / "prompt_sets"
    if not prompt_sets.exists():  # dentro do container
        prompt_sets = Path("/app/prompt_sets")
    return Settings(
        environment="test",
        database_url="sqlite://",
        storage_dir=tmp_path / "storage",
        training_dir=tmp_path / "training",
        models_dir=tmp_path / "models",
        prompt_sets_dir=prompt_sets,
        rate_limit_chat_per_minute=1000,
    )


@pytest.fixture
def provider() -> EchoTestProvider:
    return EchoTestProvider()


@pytest.fixture
def state(settings: Settings, provider: EchoTestProvider) -> AppState:
    import fakeredis

    from app.services.chat.service import ChatService
    from app.services.datasets.service import DatasetService
    from app.services.evaluation.service import EvaluationService
    from app.services.inference.manager import InferenceManager
    from app.services.models.service import ModelService
    from app.services.rag.service import RagService
    from app.services.training.service import TrainingService

    engine = init_engine("sqlite://")
    Base.metadata.create_all(engine)
    with session_scope() as s:
        seed(s)
    redis = fakeredis.FakeRedis()
    manager = InferenceManager(settings, {"transformers": provider})
    store = InMemoryVectorStore()
    embeddings = BagOfWordsTestEmbeddings()
    rag = RagService(settings, embeddings, store)
    return AppState(
        settings=settings,
        redis=redis,
        manager=manager,
        models=ModelService(settings, manager),
        chat=ChatService(settings, manager, rag),
        rag=rag,
        vector_store=store,
        embeddings=embeddings,
        datasets=DatasetService(settings),
        training=TrainingService(redis),
        evaluations=EvaluationService(settings, redis),
    )


@pytest.fixture
def client(state: AppState) -> Iterator[TestClient]:
    from app.main import create_app

    with TestClient(create_app(state)) as c:
        yield c


@pytest.fixture
def loaded(state: AppState) -> AppState:
    from app.services.inference.manager import ModelSpec

    state.manager.load_blocking(ModelSpec(key="qwen3-0.6b", provider="transformers", source="Qwen/Qwen3-0.6B", max_context=32768))
    return state


def parse_sse(text: str) -> list[tuple[str, dict]]:
    import json

    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events
