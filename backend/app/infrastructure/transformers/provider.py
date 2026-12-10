"""Provedor de inferência com Hugging Face Transformers + PyTorch (CPU).

Fluxo de uma geração (Aulas 06, 10 e 22):

1. `apply_chat_template` transforma a lista de mensagens no texto exato que o Qwen3 viu no treino
   (tokens especiais <|im_start|>/<|im_end|> e, opcionalmente, o bloco <think>).
2. O tokenizer converte o texto em IDs.
3. `model.generate` roda numa thread separada; a cada token, o `TextIteratorStreamer` entrega o texto
   decodificado para esta thread, que o repassa ao chamador.
4. Um `StoppingCriteria` consulta o `cancel_event` a cada passo — é assim que o botão "Parar" funciona.

Os pesos originais nunca são modificados: adaptadores LoRA são aplicados e mesclados (merge) apenas em
memória.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

import psutil

from app.core.config import Settings
from app.core.logging import get_logger
from app.domain.entities import ChatMessage, GenerationParams, LoadedModelInfo, ModelStatus, StreamEvent
from app.services.inference.thinking import ThinkingParser

log = get_logger(__name__)


class TransformersProvider:
    name = "transformers"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any = None
        self._tokenizer: Any = None
        self._info: LoadedModelInfo | None = None

    # ------------------------------------------------------------------ ciclo de vida

    def load(self, model_key: str, source: str, adapter_path: str | None = None) -> LoadedModelInfo:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._settings.torch_num_threads > 0:
            torch.set_num_threads(self._settings.torch_num_threads)

        process = psutil.Process(os.getpid())
        rss_before = process.memory_info().rss
        started = time.perf_counter()
        cache_dir = str(self._settings.hf_cache_dir)
        dtype = torch.bfloat16 if self._settings.transformers_dtype == "bfloat16" else torch.float32

        log.info("model_loading", extra={"fields": {"source": source, "dtype": str(dtype), "adapter": adapter_path}})
        tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=cache_dir)
        model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=dtype, cache_dir=cache_dir, low_cpu_mem_usage=True
        )
        if adapter_path:
            from peft import PeftModel

            # Aplica o adaptador e mescla W' = W + (alpha/r)·B·A apenas em memória (Aula 18).
            model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
        model.eval()

        self._model, self._tokenizer = model, tokenizer
        config = model.config
        # Memória dos pesos = Σ (elementos × bytes por elemento). É exata. A variação de RSS do processo
        # subestima logo após o carregamento porque o safetensors usa mmap: as páginas só contam quando
        # são lidas pela primeira vez (no primeiro forward).
        weights_bytes = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
        self._info = LoadedModelInfo(
            key=model_key,
            provider=self.name,
            source=source,
            status=ModelStatus.LOADED,
            adapter_key=None,
            memory_bytes=weights_bytes,
            load_seconds=round(time.perf_counter() - started, 2),
            details={
                "memory_source": "tamanho exato dos tensores de pesos (não inclui KV cache nem ativações)",
                "rss_delta_bytes_at_load": max(process.memory_info().rss - rss_before, 0),
                "dtype": str(dtype).replace("torch.", ""),
                "num_parameters": sum(p.numel() for p in model.parameters()),
                "num_hidden_layers": getattr(config, "num_hidden_layers", None),
                "hidden_size": getattr(config, "hidden_size", None),
                "num_attention_heads": getattr(config, "num_attention_heads", None),
                "num_key_value_heads": getattr(config, "num_key_value_heads", None),
                "max_position_embeddings": getattr(config, "max_position_embeddings", None),
                "vocab_size": getattr(config, "vocab_size", None),
                "torch_threads": torch.get_num_threads(),
                "adapter_path": adapter_path,
            },
        )
        log.info("model_loaded", extra={"fields": {"key": model_key, "seconds": self._info.load_seconds}})
        return self._info

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._info = None
        gc.collect()  # devolve a memória dos tensores ao alocador

    def info(self) -> LoadedModelInfo | None:
        return self._info

    # ------------------------------------------------------------------ tokens

    def _render_prompt(self, messages: Sequence[ChatMessage], enable_thinking: bool) -> str:
        return self._tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,  # argumento extra repassado ao template Jinja do Qwen3
        )

    def count_tokens(self, messages: Sequence[ChatMessage], enable_thinking: bool = False) -> int:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer não carregado.")
        return len(self._tokenizer(self._render_prompt(messages, enable_thinking))["input_ids"])

    # ------------------------------------------------------------------ geração

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        cancel_event: threading.Event,
    ) -> Iterator[StreamEvent]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Modelo não carregado.")
        tokenizer, model = self._tokenizer, self._model

        class CancelCriteria(StoppingCriteria):
            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
                return torch.full((input_ids.shape[0],), cancel_event.is_set(), dtype=torch.bool)

        prompt = self._render_prompt(messages, params.enable_thinking)
        inputs = tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])

        # skip_special_tokens remove <|im_end|>; <think>/</think> NÃO são "special" e chegam ao parser.
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600)
        do_sample = params.temperature > 0
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": params.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": params.repetition_penalty,
            "stopping_criteria": StoppingCriteriaList([CancelCriteria()]),
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs |= {"temperature": params.temperature, "top_p": params.top_p, "top_k": params.top_k}
        else:  # greedy: neutraliza os defaults de amostragem do generation_config.json do Qwen3
            gen_kwargs |= {"temperature": None, "top_p": None, "top_k": None}
        if params.seed is not None:
            torch.manual_seed(params.seed)

        result: dict[str, Any] = {}

        def _run() -> None:
            try:
                with torch.inference_mode():
                    result["output"] = model.generate(**gen_kwargs)
            except Exception as exc:  # noqa: BLE001 — repassado para a thread consumidora
                result["error"] = exc
                streamer.end()

        thread = threading.Thread(target=_run, name="generate", daemon=True)
        thread.start()

        parser = ThinkingParser(starts_in_thinking=False)
        for piece in streamer:
            for kind, text in parser.feed(piece):
                yield StreamEvent(kind=kind, text=text)
        for kind, text in parser.flush():
            yield StreamEvent(kind=kind, text=text)
        thread.join()

        if "error" in result:
            raise result["error"]
        output = result.get("output")
        completion_tokens = int(output.shape[1] - prompt_tokens) if output is not None else None
        if cancel_event.is_set():
            finish = "cancelled"
        elif completion_tokens is not None and completion_tokens >= params.max_new_tokens:
            finish = "length"
        else:
            finish = "stop"
        yield StreamEvent(
            kind="done", prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, finish_reason=finish
        )
