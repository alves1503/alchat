"""Embeddings com Sentence Transformers (Aulas 03 e 29).

Um modelo de embeddings mapeia texto → vetor de dimensão fixa (384 no MiniLM multilíngue), de modo que
textos com significado parecido fiquem próximos. É um modelo DIFERENTE do Qwen3: um encoder treinado com
aprendizado contrastivo, otimizado para similaridade, não para gerar texto.

O modelo é carregado sob demanda (lazy) e uma única vez por processo.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)


class SentenceTransformerEmbeddings:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self._cache_dir = str(settings.hf_cache_dir)
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    log.info("embedding_model_loading", extra={"fields": {"model": self.model_name}})
                    self._model = SentenceTransformer(self.model_name, device="cpu", cache_folder=self._cache_dir)
        return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        return int(self._ensure().get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._ensure()
        vectors = model.encode(list(texts), batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]
