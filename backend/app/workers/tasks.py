"""Tarefas executadas pelo worker RQ (processo separado da API).

Cada tarefa:
1. Abre suas próprias sessões de banco (nada é compartilhado com a API).
2. Atualiza status/progresso no MySQL para a UI acompanhar.
3. Consulta a flag de cancelamento no Redis entre passos.
4. Registra logs legíveis em `job_logs`.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import psutil

from alchat_training.config import TrainConfig
from alchat_training.data import read_jsonl
from app.core.config import get_settings
from app.core.logging import get_logger
from app.infrastructure.database.models import (
    DatasetVersion,
    Evaluation,
    EvaluationResult,
    JobLog,
    RegisteredModel,
    TrainingJob,
    TrainingMetric,
    utcnow,
)
from app.infrastructure.database.session import session_scope
from app.infrastructure.redis.client import cancel_key, get_redis

log = get_logger(__name__)


def _job_log(job_type: str, job_id: str, message: str, level: str = "INFO") -> None:
    log.info("job_log", extra={"fields": {"job_type": job_type, "job_id": job_id, "message": message[:500]}})
    with session_scope() as s:
        s.add(JobLog(job_type=job_type, job_id=job_id, level=level, message=message[:10_000]))


def _cancel_requested(job_type: str, job_id: str) -> bool:
    try:
        return bool(get_redis().exists(cancel_key(job_type, job_id)))
    except Exception:  # noqa: BLE001 — sem Redis, segue sem cancelamento
        return False


# =========================================================================== treino


def run_training_job(job_id: str) -> dict[str, Any]:
    from alchat_training.trainer import run_sft

    settings = get_settings()
    with session_scope() as s:
        job = s.get(TrainingJob, job_id)
        if job is None:
            raise ValueError(f"Treino {job_id} não existe.")
        if job.status == "cancelled":
            return {"status": "cancelled"}
        base: RegisteredModel = job.base_model
        dv: DatasetVersion = job.dataset_version
        cfg = TrainConfig.from_dict(job.hyperparameters)
        train_path, val_path = Path(dv.train_path), Path(dv.val_path)
        dataset_info = {"dataset_id": dv.dataset_id, "version": dv.version, "checksum": dv.checksum}
        job.status, job.started_at, job.error = "running", utcnow(), None

    # Proteção contra falta de memória: treinar com pouca RAM pode congelar a máquina inteira.
    available_gb = psutil.virtual_memory().available / 1024**3
    if available_gb < settings.training_min_free_ram_gb:
        return _fail_training(
            job_id,
            f"RAM disponível ({available_gb:.1f} GB) abaixo do mínimo configurado "
            f"({settings.training_min_free_ram_gb} GB). Descarregue o modelo de chat ou treine numa GPU remota.",
        )

    output_dir = settings.adapters_dir / job_id
    checkpoints = settings.checkpoints_dir / job_id
    last_write = [0.0]

    def on_log(metrics: dict[str, Any]) -> None:
        with session_scope() as s:
            job = s.get(TrainingJob, job_id)
            if job is None:
                return
            step = int(metrics.get("step") or 0)
            loss, eval_loss = metrics.get("loss"), metrics.get("eval_loss")
            if loss is None and eval_loss is None:
                return  # resumo final do Trainer (train_runtime etc.) — não é um ponto da série
            lr = metrics.get("learning_rate")
            s.add(TrainingMetric(job_id=job_id, step=step, epoch=metrics.get("epoch"), loss=loss, eval_loss=eval_loss,
                                 learning_rate=lr, grad_norm=metrics.get("grad_norm")))
            job.current_step, job.current_epoch = step, metrics.get("epoch")
            job.total_steps = int(metrics.get("max_steps") or 0) or job.total_steps
            if loss is not None:
                job.last_loss = float(loss)
            if eval_loss is not None:
                job.last_eval_loss = float(eval_loss)
            if lr is not None:
                job.learning_rate = float(lr)
            job.summary = {**(job.summary or {}), "elapsed_s": metrics.get("elapsed_s")}
        last_write[0] = time.time()

    try:
        result = run_sft(
            cfg,
            read_jsonl(train_path),
            read_jsonl(val_path) if val_path.exists() else [],
            output_dir,
            checkpoints,
            cache_dir=str(settings.hf_cache_dir),
            dataset_info=dataset_info,
            on_log=on_log,
            should_stop=lambda: _cancel_requested("training", job_id),
            log=lambda m: _job_log("training", job_id, m),
        )
    except Exception as exc:  # noqa: BLE001
        _job_log("training", job_id, traceback.format_exc(), level="ERROR")
        return _fail_training(job_id, f"{type(exc).__name__}: {exc}")

    from app.services.models.service import register_adapter

    with session_scope() as s:
        job = s.get(TrainingJob, job_id)
        assert job is not None
        job.status = result.status
        job.finished_at = utcnow()
        job.output_dir = result.adapter_dir
        job.hardware = result.hardware
        job.summary = {**(job.summary or {}), **result.metrics, "data_stats": result.data_stats}
        if result.status == "completed":
            # Registra o adaptador para poder ser carregado no chat e avaliado.
            adapter = register_adapter(s, Path(result.adapter_dir), key=f"adapter-{job_id[:8]}",
                                       description=f"Treino '{job.name}'")
            job.adapter_model_id = adapter.id
    get_redis().delete(cancel_key("training", job_id))
    _job_log("training", job_id, f"Treino finalizado: {result.status}")
    return {"status": result.status, "metrics": result.metrics}


def _fail_training(job_id: str, message: str) -> dict[str, Any]:
    with session_scope() as s:
        job = s.get(TrainingJob, job_id)
        if job is not None:
            job.status, job.error, job.finished_at = "failed", message, utcnow()
    _job_log("training", job_id, message, level="ERROR")
    return {"status": "failed", "error": message}


# =========================================================================== avaliação


def run_evaluation_job(evaluation_id: str) -> dict[str, Any]:
    from alchat_training.eval_runner import evaluate_models, load_prompt_set

    settings = get_settings()
    with session_scope() as s:
        ev = s.get(Evaluation, evaluation_id)
        if ev is None:
            raise ValueError(f"Avaliação {evaluation_id} não existe.")
        base_source = s.get(RegisteredModel, ev.base_model_id).source  # type: ignore[union-attr]
        adapter_path = s.get(RegisteredModel, ev.adapter_model_id).path if ev.adapter_model_id else None  # type: ignore[union-attr]
        reference: list[dict[str, Any]] = []
        if ev.dataset_version_id:
            dv = s.get(DatasetVersion, ev.dataset_version_id)
            if dv is not None and Path(dv.val_path).exists():
                reference = read_jsonl(Path(dv.val_path))
        prompt_set = load_prompt_set(settings.prompt_sets_dir / f"{ev.prompt_set}.json")
        config = dict(ev.config or {})
        ev.status = "running"

    def on_result(row: dict[str, Any]) -> None:
        with session_scope() as s:
            s.add(EvaluationResult(evaluation_id=evaluation_id, **row))

    try:
        summary = evaluate_models(
            base_source,
            adapter_path,
            prompt_set,
            reference_records=reference,
            cache_dir=str(settings.hf_cache_dir),
            consistency_samples=int(config.get("consistency_samples", 2)),
            max_new_tokens=int(config.get("max_new_tokens", 160)),
            log=lambda m: _job_log("evaluation", evaluation_id, m),
            on_result=on_result,
            should_stop=lambda: _cancel_requested("evaluation", evaluation_id),
        )
    except Exception as exc:  # noqa: BLE001
        _job_log("evaluation", evaluation_id, traceback.format_exc(), level="ERROR")
        with session_scope() as s:
            ev = s.get(Evaluation, evaluation_id)
            if ev is not None:
                ev.status, ev.error, ev.finished_at = "failed", f"{type(exc).__name__}: {exc}", utcnow()
        return {"status": "failed"}

    with session_scope() as s:
        ev = s.get(Evaluation, evaluation_id)
        assert ev is not None
        ev.status, ev.summary, ev.finished_at = "completed", summary, utcnow()
    _job_log("evaluation", evaluation_id, "Avaliação concluída.")
    return {"status": "completed", "summary": summary}


# =========================================================================== ingestão RAG


def run_ingestion_job(document_id: str) -> dict[str, Any]:
    from app.infrastructure.qdrant.store import QdrantVectorStore
    from app.services.rag.service import RagService

    settings = get_settings()
    service = RagService(
        settings,
        _embeddings_singleton(settings),
        QdrantVectorStore(settings.qdrant_url, settings.qdrant_collection),
    )
    with session_scope() as s:
        return service.ingest(s, document_id)


_EMBEDDINGS: Any = None


def _embeddings_singleton(settings: Any) -> Any:
    """O worker é um processo de longa duração (com `--worker-class` padrão, o job roda num fork);
    manter o modelo em variável de módulo evita recarregá-lo quando o processo é reaproveitado."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        from app.services.embeddings.service import SentenceTransformerEmbeddings

        _EMBEDDINGS = SentenceTransformerEmbeddings(settings)
    return _EMBEDDINGS
