"""Criação, acompanhamento e cancelamento de treinos (Aula 27).

A API só valida, grava o job e enfileira. O trabalho pesado acontece em `app/workers/tasks.py`.
"""

from __future__ import annotations

from typing import Any

from redis import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from alchat_training.config import TrainConfig
from app.core.errors import ConflictError, ValidationFailed
from app.infrastructure.database.models import DatasetVersion, JobLog, RegisteredModel, TrainingJob, TrainingMetric
from app.infrastructure.redis.client import QUEUE_TRAINING, cancel_key, commit_and_enqueue
from app.repositories.base import audit, get_or_404

ACTIVE_STATUSES = ("queued", "running", "cancelling")
CANCELLABLE = ("queued", "running")


class TrainingService:
    def __init__(self, redis: Redis | None) -> None:
        self._redis = redis

    def create_job(self, session: Session, name: str, base_model_key: str, dataset_version_id: int, hyperparameters: dict[str, Any], notes: str | None) -> TrainingJob:
        base = session.scalar(select(RegisteredModel).where(RegisteredModel.key == base_model_key))
        if base is None or base.kind != "base" or base.provider != "transformers":
            raise ValidationFailed("O modelo base deve ser um modelo 'base' do provedor Transformers (pesos HF).")
        get_or_404(session, DatasetVersion, dataset_version_id, "Versão de dataset")
        try:
            cfg = TrainConfig.from_dict({**hyperparameters, "base_model": base.source})
        except (TypeError, ValueError) as exc:
            raise ValidationFailed(f"Hiperparâmetros inválidos: {exc}") from exc
        if session.scalar(select(TrainingJob).where(TrainingJob.status.in_(ACTIVE_STATUSES))):
            raise ConflictError("Já existe um treino em fila ou em execução. Aguarde ou cancele-o.")

        job = TrainingJob(
            name=name,
            base_model_id=base.id,
            dataset_version_id=dataset_version_id,
            hyperparameters=cfg.to_dict(),
            status="queued",
            notes=notes,
        )
        session.add(job)
        session.flush()
        audit(session, "training.create", "training_job", job.id, base=base.key, dataset_version=dataset_version_id)
        if self._redis is not None:
            commit_and_enqueue(session, self._redis, QUEUE_TRAINING, "app.workers.tasks.run_training_job", job, "training")
        return job

    def cancel(self, session: Session, job_id: str) -> TrainingJob:
        job = get_or_404(session, TrainingJob, job_id, "Treino")
        if job.status not in CANCELLABLE:
            raise ConflictError(f"O treino está '{job.status}' e não pode ser cancelado.")
        if job.status == "queued":
            if self._redis is not None and job.rq_job_id:
                from rq.job import Job

                try:
                    Job.fetch(job.rq_job_id, connection=self._redis).cancel()
                except Exception:  # noqa: BLE001 — job pode já ter saído da fila
                    pass
            job.status = "cancelled"
        elif self._redis is not None:
            # Cancelamento cooperativo: o callback do Trainer verifica esta chave a cada passo.
            self._redis.set(cancel_key("training", job.id), "1", ex=24 * 3600)
            job.status = "cancelling"
        audit(session, "training.cancel", "training_job", job.id)
        return job

    def metrics(self, session: Session, job_id: str) -> list[TrainingMetric]:
        return list(session.scalars(select(TrainingMetric).where(TrainingMetric.job_id == job_id).order_by(TrainingMetric.step, TrainingMetric.id)))

    def logs(self, session: Session, job_type: str, job_id: str, limit: int = 300) -> list[JobLog]:
        rows = session.scalars(
            select(JobLog).where(JobLog.job_type == job_type, JobLog.job_id == job_id).order_by(JobLog.id.desc()).limit(limit)
        )
        return list(reversed(list(rows)))
