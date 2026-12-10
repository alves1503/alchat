"""Provedor de inferência via API HTTP do Ollama (https://github.com/ollama/ollama/blob/main/docs/api.md).

O Ollama executa modelos GGUF quantizados com llama.cpp — muito mais leve em CPU que fp32. Diferenças
relevantes em relação ao provedor Transformers:

- Não aceita adaptadores PEFT diretamente (exigiria conversão para GGUF + Modelfile com ADAPTER).
- O controle de contexto é feito pelo parâmetro `num_ctx`.
- `think` (Ollama >= 0.9) separa o raciocínio do Qwen3 no campo `message.thinking`.
- Não expõe o tokenizer; a contagem de tokens usa o tokenizer do Hugging Face quando disponível,
  senão uma aproximação explícita (sinalizada como tal).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

import httpx

from app.core.config import Settings
from app.core.logging import get_logger
from app.domain.entities import ChatMessage, GenerationParams, LoadedModelInfo, ModelStatus, StreamEvent
from app.services.inference.thinking import ThinkingParser

log = get_logger(__name__)


class OllamaProvider:
    name = "ollama"

    def __init__(self, settings: Settings, tokenizer_source: str = "Qwen/Qwen3-0.6B") -> None:
        self._settings = settings
        self._base = settings.ollama_url.rstrip("/")
        self._tokenizer_source = tokenizer_source
        self._tokenizer: Any = None
        self._info: LoadedModelInfo | None = None
        self.supports_think_field = True

    # ------------------------------------------------------------------ utilidades HTTP

    def version(self) -> str | None:
        try:
            return httpx.get(f"{self._base}/api/version", timeout=3).json().get("version")
        except httpx.HTTPError:
            return None

    def _installed_tags(self) -> set[str]:
        resp = httpx.get(f"{self._base}/api/tags", timeout=10)
        resp.raise_for_status()
        return {m["name"] for m in resp.json().get("models", [])}

    def _pull(self, tag: str) -> None:
        log.info("ollama_pull_start", extra={"fields": {"tag": tag}})
        with httpx.stream("POST", f"{self._base}/api/pull", json={"model": tag, "stream": True}, timeout=None) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line and (status := json.loads(line)).get("error"):
                    raise RuntimeError(f"Ollama pull falhou: {status['error']}")
        log.info("ollama_pull_done", extra={"fields": {"tag": tag}})

    # ------------------------------------------------------------------ ciclo de vida

    def load(self, model_key: str, source: str, adapter_path: str | None = None) -> LoadedModelInfo:
        if adapter_path:
            raise ValueError("O provedor Ollama não carrega adaptadores PEFT. Use o provedor Transformers.")
        version = self.version()
        if version is None:
            raise ConnectionError(
                f"Ollama inacessível em {self._base}. Inicie com: docker compose --profile ollama up -d ollama"
            )
        started = time.perf_counter()
        tag = source if ":" in source else f"{source}:latest"
        if tag not in self._installed_tags():
            self._pull(tag)
        # Uma requisição sem prompt apenas carrega o modelo na memória; keep_alive mantém carregado.
        httpx.post(f"{self._base}/api/generate", json={"model": tag, "keep_alive": "30m"}, timeout=300).raise_for_status()
        major_minor = tuple(int(x) for x in version.split(".")[:2] if x.isdigit())
        self.supports_think_field = major_minor >= (0, 9)
        self._info = LoadedModelInfo(
            key=model_key,
            provider=self.name,
            source=tag,
            status=ModelStatus.LOADED,
            memory_bytes=self._loaded_size(tag),
            load_seconds=round(time.perf_counter() - started, 2),
            details={"ollama_version": version, "quantization": "ver `ollama show`", "think_field": self.supports_think_field},
        )
        return self._info

    def _loaded_size(self, tag: str) -> int | None:
        try:
            for m in httpx.get(f"{self._base}/api/ps", timeout=5).json().get("models", []):
                if m.get("name") == tag or m.get("model") == tag:
                    return int(m.get("size", 0)) or None
        except httpx.HTTPError:
            return None
        return None

    def unload(self) -> None:
        if self._info is not None:
            try:
                httpx.post(f"{self._base}/api/generate", json={"model": self._info.source, "keep_alive": 0}, timeout=30)
            except httpx.HTTPError:
                log.warning("ollama_unload_failed")
        self._info = None

    def info(self) -> LoadedModelInfo | None:
        if self._info is not None:
            self._info.memory_bytes = self._loaded_size(self._info.source) or self._info.memory_bytes
        return self._info

    # ------------------------------------------------------------------ tokens

    def count_tokens(self, messages: Sequence[ChatMessage], enable_thinking: bool = False) -> int:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self._tokenizer_source, cache_dir=str(self._settings.hf_cache_dir)
                )
            except Exception:  # noqa: BLE001 — sem rede/sem cache: usa aproximação documentada
                self._tokenizer = False
        if self._tokenizer:
            text = self._tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.content} for m in messages],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            return len(self._tokenizer(text)["input_ids"])
        # Aproximação: ~3,5 caracteres por token para texto em português/inglês.
        return int(sum(len(m.content) for m in messages) / 3.5) + 8 * len(messages)

    # ------------------------------------------------------------------ geração

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        cancel_event: threading.Event,
    ) -> Iterator[StreamEvent]:
        if self._info is None:
            raise RuntimeError("Modelo não carregado.")
        options: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "num_predict": params.max_new_tokens,
            "repeat_penalty": params.repetition_penalty,
            "num_ctx": params.context_window,
        }
        if params.seed is not None:
            options["seed"] = params.seed
        body: dict[str, Any] = {
            "model": self._info.source,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": options,
            "keep_alive": "30m",
        }
        if self.supports_think_field:
            body["think"] = params.enable_thinking

        parser = ThinkingParser()  # fallback caso o Ollama devolva <think> inline
        prompt_tokens = completion_tokens = None
        finish = "stop"
        with httpx.stream("POST", f"{self._base}/api/chat", json=body, timeout=httpx.Timeout(10, read=600)) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if cancel_event.is_set():
                    finish = "cancelled"
                    break  # fechar a conexão faz o Ollama abortar a geração
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    yield StreamEvent(kind="thinking", text=msg["thinking"])
                if msg.get("content"):
                    for kind, text in parser.feed(msg["content"]):
                        yield StreamEvent(kind=kind, text=text)
                if chunk.get("done"):
                    prompt_tokens = chunk.get("prompt_eval_count")
                    completion_tokens = chunk.get("eval_count")
                    finish = chunk.get("done_reason") or "stop"
        for kind, text in parser.flush():
            yield StreamEvent(kind=kind, text=text)
        yield StreamEvent(
            kind="done", prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, finish_reason=finish
        )
