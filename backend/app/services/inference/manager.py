"""Gerenciador de inferência: garante UM modelo carregado e UMA geração por vez.

Por que serializar gerações? Em CPU, duas gerações simultâneas disputam os mesmos núcleos e a mesma banda
de memória: cada uma fica ~2× mais lenta e o uso de RAM do KV cache dobra. Para um laboratório pessoal,
uma fila curta (com timeout) é melhor. Servidores como vLLM resolvem isso com *continuous batching*
(Aula 38).

O carregamento roda numa thread de fundo: baixar e carregar pesos pode levar minutos, e a API precisa
continuar respondendo (o frontend consulta `GET /models/status`).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

from app.core.config import Settings
from app.core.errors import BusyError, ModelNotLoadedError
from app.core.logging import get_logger
from app.domain.entities import LoadedModelInfo, ModelStatus
from app.domain.interfaces import ModelProvider

log = get_logger(__name__)


@dataclass(slots=True)
class ModelSpec:
    key: str
    provider: str
    source: str
    adapter_path: str | None = None
    max_context: int | None = None


class InferenceManager:
    def __init__(self, settings: Settings, providers: dict[str, ModelProvider]) -> None:
        self._settings = settings
        self._providers = providers
        self._active: ModelProvider | None = None
        self._spec: ModelSpec | None = None
        self._status = ModelStatus.UNLOADED
        self._error: str | None = None
        self._loading_spec: ModelSpec | None = None
        self._loading_started: float | None = None
        self._state_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._generating = False

    # ------------------------------------------------------------------ estado

    @property
    def provider(self) -> ModelProvider:
        if self._active is None or self._status != ModelStatus.LOADED:
            raise ModelNotLoadedError("Nenhum modelo carregado. Carregue um modelo na tela Modelos.")
        return self._active

    @property
    def spec(self) -> ModelSpec | None:
        return self._spec if self._status == ModelStatus.LOADED else None

    @property
    def is_generating(self) -> bool:
        return self._generating

    def status(self) -> dict[str, object]:
        info: LoadedModelInfo | None = self._active.info() if self._active and self._status == ModelStatus.LOADED else None
        return {
            "status": self._status.value,
            "model_key": self._spec.key if self._spec and self._status == ModelStatus.LOADED else None,
            "loading_model_key": self._loading_spec.key if self._loading_spec else None,
            "loading_elapsed_s": round(time.time() - self._loading_started, 1) if self._loading_started else None,
            "provider": self._spec.provider if self._spec and self._status == ModelStatus.LOADED else None,
            "generating": self._generating,
            "error": self._error,
            "info": asdict(info) if info else None,
        }

    # ------------------------------------------------------------------ carregar / descarregar

    def start_load(self, spec: ModelSpec) -> None:
        if spec.provider not in self._providers:
            raise ValueError(f"Provedor desconhecido: {spec.provider}")
        with self._state_lock:
            if self._status == ModelStatus.LOADING:
                raise BusyError("Já existe um modelo sendo carregado.")
            self._status = ModelStatus.LOADING
            self._loading_spec = spec
            self._loading_started = time.time()
            self._error = None
        threading.Thread(target=self._load, args=(spec,), name="model-load", daemon=True).start()

    def load_blocking(self, spec: ModelSpec) -> None:
        """Usado em testes e no autoload."""
        with self._state_lock:
            self._status = ModelStatus.LOADING
            self._loading_spec = spec
            self._loading_started = time.time()
        self._load(spec)

    def _load(self, spec: ModelSpec) -> None:
        # Espera qualquer geração em andamento terminar antes de trocar o modelo.
        with self._gen_lock:
            try:
                if self._active is not None:
                    self._active.unload()
                    self._active = None
                provider = self._providers[spec.provider]
                provider.load(spec.key, spec.source, spec.adapter_path)
                with self._state_lock:
                    self._active, self._spec, self._status = provider, spec, ModelStatus.LOADED
            except Exception as exc:  # noqa: BLE001 — erro exibido na UI
                log.exception("model_load_failed", extra={"fields": {"key": spec.key}})
                with self._state_lock:
                    self._active, self._spec, self._status = None, None, ModelStatus.ERROR
                    self._error = f"{type(exc).__name__}: {exc}"
            finally:
                with self._state_lock:
                    self._loading_spec = None
                    self._loading_started = None

    def unload(self) -> None:
        with self._gen_lock, self._state_lock:
            if self._active is not None:
                self._active.unload()
            self._active, self._spec = None, None
            self._status = ModelStatus.UNLOADED
            self._error = None

    # ------------------------------------------------------------------ geração

    @contextmanager
    def generation_slot(self) -> Iterator[ModelProvider]:
        acquired = self._gen_lock.acquire(timeout=self._settings.generation_lock_timeout_s)
        if not acquired:
            raise BusyError("O modelo está ocupado com outra geração. Tente novamente em instantes.")
        try:
            provider = self.provider
            self._generating = True
            yield provider
        finally:
            self._generating = False
            self._gen_lock.release()
