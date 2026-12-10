"""Treino LoRA/QLoRA fora da aplicação — mesmo código que o worker usa (alchat_training.trainer).

Exemplos:
    # CPU, teste rápido (3 passos)
    python scripts/train_lora.py --config configs/cpu-smoke.yaml --dataset datasets/alchat_tutor_ptbr.jsonl

    # GPU na nuvem
    python scripts/train_lora.py --config configs/gpu-lora.yaml --dataset datasets/alchat_tutor_ptbr.jsonl --output out/tutor-gpu

O adaptador resultante (adapter_model.safetensors + adapter_config.json + alchat_meta.json) pode ser copiado
para training/adapters/<nome>/ na máquina local e registrado com "Procurar adaptadores" na tela Modelos.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import _path  # noqa: F401

from alchat_training.config import TrainConfig
from alchat_training.data import parse_records, split_train_validation, validate_example
from alchat_training.trainer import run_sft


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="YAML com os hiperparâmetros (ver configs/).")
    ap.add_argument("--dataset", type=Path, required=True, help="JSON ou JSONL no formato de mensagens.")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="Fração para validação (padrão 0.2).")
    ap.add_argument("--output", type=Path, default=None, help="Pasta do adaptador (padrão: adapters/<data-hora>).")
    ap.add_argument("--cache-dir", default=None, help="Cache do Hugging Face (padrão: o do sistema).")
    args = ap.parse_args()

    config = TrainConfig.from_yaml(args.config)
    records = parse_records(args.dataset.read_text(encoding="utf-8"), args.dataset.name)
    valid = [r for r in records if not validate_example(r)]
    if len(valid) != len(records):
        print(f"Aviso: {len(records) - len(valid)} exemplo(s) inválido(s) ignorado(s).")
    train, val = split_train_validation(valid, args.val_ratio, config.seed)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.output or Path("adapters") / f"cli-{stamp}"
    result = run_sft(
        config,
        train,
        val,
        out,
        Path("checkpoints") / out.name,
        cache_dir=args.cache_dir,
        dataset_info={"source": str(args.dataset), "train": len(train), "validation": len(val)},
        on_log=lambda m: print(json.dumps(m, ensure_ascii=False)),
    )
    print(json.dumps({"status": result.status, "adapter_dir": result.adapter_dir, "metrics": result.metrics}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
