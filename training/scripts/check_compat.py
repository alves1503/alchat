"""Verifica, sem baixar pesos, se as bibliotecas instaladas suportam o Qwen3 e o pipeline do ALCHAT.

    python scripts/check_compat.py [--model Qwen/Qwen3-0.6B]

Baixa apenas config.json e o tokenizer (poucos MB). Sai com código 1 se algo essencial faltar.
"""

from __future__ import annotations

import argparse
import inspect
import sys

import _path  # noqa: F401


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = ap.parse_args()
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("OK    " if cond else "FALHA ") + msg)
        ok = ok and cond

    import datasets
    import peft
    import torch
    import transformers
    import trl
    from packaging.version import Version

    print(f"torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__} | trl {trl.__version__} | datasets {datasets.__version__}")
    check(Version(transformers.__version__) >= Version("4.51.0"), "transformers >= 4.51 (arquitetura qwen3)")
    from trl import SFTConfig

    params = inspect.signature(SFTConfig.__init__).parameters
    check("completion_only_loss" in params, "TRL SFTConfig tem completion_only_loss")
    check("max_length" in params, "TRL SFTConfig tem max_length")

    from transformers import AutoConfig, AutoTokenizer

    cfg = AutoConfig.from_pretrained(args.model)
    check(cfg.model_type == "qwen3", f"model_type = {cfg.model_type}")
    print(f"      camadas={cfg.num_hidden_layers} heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} hidden={cfg.hidden_size}")
    tok = AutoTokenizer.from_pretrained(args.model)
    check(tok.is_fast, "tokenizer rápido (necessário para offsets da máscara de loss)")
    rendered = tok.apply_chat_template([{"role": "user", "content": "oi"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    check("<|im_start|>assistant" in rendered, "chat template aceita enable_thinking")

    from alchat_training.tokenization import tokenize_example

    msgs = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    out = tokenize_example(tok, msgs, 128)
    target = tok.decode([t for t, m in zip(out.input_ids, out.completion_mask, strict=True) if m])
    check(target.strip().startswith("4"), f"máscara de loss cobre só a resposta: {target!r}")
    print(f"CUDA disponível: {torch.cuda.is_available()}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
