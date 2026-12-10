"""Compara o modelo base com um adaptador num conjunto fixo de perguntas — mesmo código do worker.

Exemplo:
    python scripts/evaluate.py --adapter adapters/80b2c89a-... --prompt-set evaluations/prompt_sets/estilo-alchat.json \\
        --reference datasets/alchat_tutor_ptbr.jsonl --out resultado.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _path  # noqa: F401

from alchat_training.data import parse_records, validate_example
from alchat_training.eval_runner import evaluate_models, load_prompt_set


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None, help="Pasta do adaptador. Sem ela, avalia só o base.")
    ap.add_argument("--prompt-set", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None, help="JSON/JSONL para perplexidade (use dados NÃO vistos no treino).")
    ap.add_argument("--consistency-samples", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", type=Path, default=None, help="Salva o resultado completo em JSON.")
    args = ap.parse_args()

    refs = []
    if args.reference:
        refs = [r for r in parse_records(args.reference.read_text(encoding="utf-8"), args.reference.name) if not validate_example(r)]
    results: list[dict] = []
    summary = evaluate_models(
        args.base_model,
        args.adapter,
        load_prompt_set(args.prompt_set),
        reference_records=refs,
        cache_dir=args.cache_dir,
        consistency_samples=args.consistency_samples,
        max_new_tokens=args.max_new_tokens,
        on_result=results.append,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
