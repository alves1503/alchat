"""Executor de avaliação base × adaptador (Aula 21).

Truque de memória: carregamos o modelo base UMA vez e aplicamos o adaptador com PEFT sem mesclar.
`with model.disable_adapter():` desliga temporariamente o ramo LoRA — obtemos as duas variantes com uma
única cópia dos pesos na RAM, e a comparação é justa (mesmos pesos base, mesmo tokenizer, mesmo prompt).
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from alchat_training.evaluation import auto_score, consistency, perplexity, run_checks

LogFn = Callable[[str], None]
ResultFn = Callable[[dict[str, Any]], None]
StopFn = Callable[[], bool]


def load_prompt_set(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("prompts"), list) or not data["prompts"]:
        raise ValueError(f"Prompt set {path.name} sem prompts.")
    return data


def _messages_for(prompt: dict[str, Any]) -> list[dict[str, str]]:
    if "messages" in prompt:
        return prompt["messages"]
    msgs = [{"role": "system", "content": prompt["system"]}] if prompt.get("system") else []
    return msgs + [{"role": "user", "content": prompt["prompt"]}]


def generate(model: Any, tokenizer: Any, messages: list[dict[str, str]], temperature: float, max_new_tokens: int, seed: int | None = None) -> tuple[str, int, int]:
    import torch

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "pad_token_id": tokenizer.eos_token_id}
    if temperature > 0:
        kwargs |= {"do_sample": True, "temperature": temperature, "top_p": 0.8, "top_k": 20}
    else:
        kwargs |= {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    if seed is not None:
        torch.manual_seed(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    latency_ms = int((time.perf_counter() - started) * 1000)
    new_tokens = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), latency_ms, int(new_tokens.shape[0])


def evaluate_models(
    base_model: str,
    adapter_path: str | None,
    prompt_set: dict[str, Any],
    *,
    reference_records: Sequence[dict[str, Any]] = (),
    cache_dir: str | None = None,
    consistency_samples: int = 2,
    max_new_tokens: int | None = None,
    log: LogFn = print,
    on_result: ResultFn | None = None,
    should_stop: StopFn | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gen_cfg = prompt_set.get("generation", {})
    temperature = float(gen_cfg.get("temperature", 0.0))
    max_tokens = int(max_new_tokens or gen_cfg.get("max_new_tokens", 160))
    sample_temp = float(prompt_set.get("consistency_temperature", 0.7))

    log(f"Carregando {base_model}{' + adaptador' if adapter_path else ''}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
    # bf16 também em CPU: medido ~1,7× mais rápido que fp32 nesta máquina (decodificação limitada por banda
    # de memória). Base e adaptador usam o MESMO dtype, então a comparação continua justa.
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, cache_dir=cache_dir, low_cpu_mem_usage=True)
    if torch.cuda.is_available():
        model = model.to("cuda")
    variants = ["base"]
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        variants.append("adapter")
    model.eval()

    def variant_ctx(variant: str) -> contextlib.AbstractContextManager[Any]:
        if adapter_path and variant == "base":
            return model.disable_adapter()
        return contextlib.nullcontext()

    summary: dict[str, Any] = {v: {"latency_ms": [], "tokens": [], "scores": [], "consistency": []} for v in variants}
    prompts = prompt_set["prompts"]
    for idx, prompt in enumerate(prompts, start=1):
        if should_stop and should_stop():
            log("Avaliação cancelada.")
            break
        messages = _messages_for(prompt)
        for variant in variants:
            with variant_ctx(variant):
                output, latency, n_tokens = generate(model, tokenizer, messages, temperature, max_tokens, seed=0)
                samples = [output]
                for s in range(max(0, consistency_samples)):
                    samples.append(generate(model, tokenizer, messages, sample_temp, max_tokens, seed=1000 + s)[0])
            checks = run_checks(output, prompt.get("checks", {}))
            row = {
                "prompt_id": prompt["id"],
                "variant": variant,
                "prompt": messages[-1]["content"],
                "output": output,
                "latency_ms": latency,
                "completion_tokens": n_tokens,
                "checks": checks,
                "auto_score": auto_score(checks),
                "consistency": consistency(samples) if consistency_samples > 0 else None,
            }
            s = summary[variant]
            s["latency_ms"].append(latency)
            s["tokens"].append(n_tokens)
            if row["auto_score"] is not None:
                s["scores"].append(row["auto_score"])
            if row["consistency"] is not None:
                s["consistency"].append(row["consistency"])
            if on_result:
                on_result(row)
        log(f"Prompt {idx}/{len(prompts)} avaliado ({prompt['id']}).")

    def mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    final: dict[str, Any] = {}
    for variant in variants:
        s = summary[variant]
        total_ms, total_tok = sum(s["latency_ms"]), sum(s["tokens"])
        final[variant] = {
            "mean_auto_score": mean(s["scores"]),
            "mean_consistency": mean(s["consistency"]),
            "mean_latency_ms": mean(s["latency_ms"]),
            "tokens_per_second": round(total_tok / (total_ms / 1000), 2) if total_ms else None,
            "prompts_evaluated": len(s["latency_ms"]),
        }
        if reference_records and not (should_stop and should_stop()):
            log(f"Calculando perplexidade ({variant}) em {len(reference_records)} exemplos de referência...")
            with variant_ctx(variant):
                final[variant]["perplexity"] = perplexity(model, tokenizer, reference_records)
        else:
            final[variant]["perplexity"] = {"perplexity": None, "reason": "sem dataset de referência"}
    return final
