"""Pipeline de Supervised Fine-Tuning com LoRA (Aulas 17–19).

Etapas (numeradas como no requisito 7.2 e nos logs):
 1. modelo base   2. dataset   3. validação   4. tokenização   5. hiperparâmetros
 6. preparação do modelo (LoRA)   7. treino   8. métricas (callback)   9. salvar adaptador

Este módulo não conhece FastAPI, MySQL ou Redis. Quem o chama injeta:
- `on_log(metrics: dict)`  → recebe loss/lr/epoch a cada `logging_steps`;
- `should_stop() -> bool`  → consultado a cada passo para cancelamento cooperativo;
- `log(msg: str)`          → mensagens humanas de progresso.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alchat_training.config import TrainConfig
from alchat_training.data import checksum_records, validate_example
from alchat_training.hardware import describe_hardware
from alchat_training.tokenization import build_tokenized_dataset

LogFn = Callable[[str], None]
MetricsFn = Callable[[dict[str, Any]], None]
StopFn = Callable[[], bool]


class TrainingCancelled(Exception):
    pass


@dataclass(slots=True)
class TrainResult:
    adapter_dir: str
    status: str  # completed | cancelled
    metrics: dict[str, Any] = field(default_factory=dict)
    data_stats: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)


def _noop_log(msg: str) -> None:
    print(msg, flush=True)


def run_sft(
    config: TrainConfig,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    output_dir: Path,
    checkpoints_dir: Path,
    *,
    cache_dir: str | None = None,
    dataset_info: dict[str, Any] | None = None,
    on_log: MetricsFn | None = None,
    should_stop: StopFn | None = None,
    log: LogFn = _noop_log,
) -> TrainResult:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    from datasets import Dataset

    config.validate()
    hardware = describe_hardware()
    cuda = torch.cuda.is_available()
    log(f"[1/9] Modelo base: {config.base_model} | dispositivo: {'cuda' if cuda else 'cpu'}")

    # ---- 2–3. dataset e validação -------------------------------------------------------------
    log(f"[2/9] Dataset: {len(train_records)} treino / {len(val_records)} validação")
    for split, records in (("treino", train_records), ("validação", val_records)):
        for i, rec in enumerate(records):
            if errs := validate_example(rec):
                raise ValueError(f"[3/9] Exemplo inválido no {split} (#{i}): {'; '.join(errs)}")
    if not train_records:
        raise ValueError("[3/9] O split de treino está vazio.")
    log("[3/9] Validação OK")

    if config.use_qlora and not cuda:
        raise RuntimeError(
            "QLoRA requer GPU NVIDIA com CUDA e a biblioteca bitsandbytes. Desative 'use_qlora' para treinar em CPU "
            "ou execute este treino numa máquina com GPU (veja docs/tutorials/treino-gpu-nuvem.md)."
        )

    set_seed(config.seed)

    # ---- 4. tokenização ------------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, cache_dir=cache_dir)
    train_rows, train_stats = build_tokenized_dataset(tokenizer, train_records, config.max_seq_length)
    val_rows, val_stats = build_tokenized_dataset(tokenizer, val_records, config.max_seq_length)
    data_stats = {"train": train_stats, "validation": val_stats}
    log(f"[4/9] Tokenização: {json.dumps(data_stats, ensure_ascii=False)}")
    if not train_rows:
        raise ValueError("[4/9] Nenhum exemplo de treino sobrou após a tokenização (max_seq_length pequeno demais?).")
    if train_stats["truncated"]:
        log(f"      Aviso: {train_stats['truncated']} exemplo(s) truncado(s) em {config.max_seq_length} tokens.")

    # ---- 5. hiperparâmetros --------------------------------------------------------------------
    effective_batch = config.batch_size * config.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_rows) / effective_batch))
    total_steps = config.max_steps if config.max_steps > 0 else math.ceil(steps_per_epoch * config.epochs)
    log(f"[5/9] Hiperparâmetros: batch efetivo={effective_batch}, passos≈{total_steps}, lr={config.learning_rate}")

    # ---- 6. modelo + LoRA ----------------------------------------------------------------------
    model_kwargs: dict[str, Any] = {"cache_dir": cache_dir, "low_cpu_mem_usage": True}
    use_bf16 = cuda and torch.cuda.is_bf16_supported()
    use_fp16 = cuda and not use_bf16
    if config.use_qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )
        model_kwargs["device_map"] = {"": 0}
    else:
        # Em CPU usamos fp32: estável e rápido o bastante para 0.6B; em GPU, bf16/fp16.
        model_kwargs["torch_dtype"] = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    if config.use_qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config.gradient_checkpointing)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"[6/9] LoRA aplicado: {trainable:,} parâmetros treináveis de {total:,} ({100 * trainable / total:.3f}%)")

    # ---- 7–8. treino com callbacks ---------------------------------------------------------------
    started = time.time()

    class ProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
            if on_log and logs:
                on_log({**logs, "step": state.global_step, "epoch": state.epoch, "max_steps": state.max_steps,
                        "elapsed_s": round(time.time() - started, 1)})

        def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
            if should_stop and should_stop():
                log("Cancelamento solicitado — interrompendo após este passo.")
                control.should_training_stop = True
                control.should_save = False
            return control

    has_val = bool(val_rows)
    sft_args = SFTConfig(
        output_dir=str(checkpoints_dir),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.epochs,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler,
        logging_steps=config.logging_steps,
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch",
        save_total_limit=2,
        seed=config.seed,
        bf16=use_bf16,
        fp16=use_fp16,
        use_cpu=not cuda,
        gradient_checkpointing=config.gradient_checkpointing,
        report_to="none",
        dataloader_num_workers=0,
        max_length=config.max_seq_length,
        packing=False,
        completion_only_loss=True,  # usa nossa completion_mask (ADR-006)
        dataset_kwargs={"skip_prepare_dataset": False},
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(val_rows) if has_val else None,
        processing_class=tokenizer,
        callbacks=[ProgressCallback()],
    )
    log(f"[7/9] Treinando ({total_steps} passos previstos)...")
    train_output = trainer.train()
    cancelled = bool(should_stop and should_stop())

    metrics: dict[str, Any] = {
        "train_loss": train_output.training_loss,
        "train_runtime_s": round(train_output.metrics.get("train_runtime", 0.0), 1),
        "global_step": train_output.global_step,
        "trainable_params": trainable,
        "total_params": total,
        "effective_batch": effective_batch,
    }
    if has_val and not cancelled:
        # Reaproveita a avaliação que o Trainer já fez no último passo (fim de época); só reavalia se faltar.
        final_step = trainer.state.global_step
        logged = [h for h in trainer.state.log_history if "eval_loss" in h and h.get("step") == final_step]
        eval_metrics = logged[-1] if logged else trainer.evaluate()
        metrics["eval_loss"] = eval_metrics.get("eval_loss")
        if metrics["eval_loss"] is not None:
            metrics["eval_perplexity"] = math.exp(min(metrics["eval_loss"], 50))
    log(f"[8/9] Métricas: {json.dumps(metrics)}")

    # ---- 9. salvar adaptador (somente A e B; o modelo base continua intacto) ----------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    meta = {
        "format": "alchat-adapter/v1",
        "status": "cancelled" if cancelled else "completed",
        "base_model": config.base_model,
        "created_at": datetime.now(UTC).isoformat(),
        "config": config.to_dict(),
        "dataset": {**(dataset_info or {}), "train_checksum": checksum_records(train_records)},
        "data_stats": data_stats,
        "metrics": metrics,
        "hardware": hardware,
    }
    (output_dir / "alchat_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[9/9] Adaptador salvo em {output_dir}")
    return TrainResult(
        adapter_dir=str(output_dir),
        status="cancelled" if cancelled else "completed",
        metrics=metrics,
        data_stats=data_stats,
        hardware=hardware,
    )
