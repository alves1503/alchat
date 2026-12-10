"""Criação de avaliações e consulta de resultados (Aula 21)."""

from __future__ import annotations

import re
from pathlib import Path

from redis import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ConflictError, ValidationFailed
from app.infrastructure.database.models import DatasetVersion, Evaluation, EvaluationResult, RegisteredModel
from app.infrastructure.redis.client import QUEUE_EVALUATION, commit_and_enqueue
from app.repositories.base import audit, get_or_404

_SAFE_SET = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class EvaluationService:
    def __init__(self, settings: Settings, redis: Redis | None) -> None:
        self._settings = settings
        self._redis = redis

    def prompt_sets(self) -> list[str]:
        d = self._settings.prompt_sets_dir
        return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

    def prompt_set_path(self, name: str) -> Path:
        # Nome validado por regex: impede path traversal ("../../").
        if not _SAFE_SET.match(name) or name not in self.prompt_sets():
            raise ValidationFailed(f"Prompt set '{name}' não encontrado. Disponíveis: {self.prompt_sets()}")
        return self._settings.prompt_sets_dir / f"{name}.json"

    def create(
        self,
        session: Session,
        name: str,
        adapter_key: str | None,
        base_key: str | None,
        prompt_set: str,
        dataset_version_id: int | None,
        consistency_samples: int,
        max_new_tokens: int,
    ) -> Evaluation:
        self.prompt_set_path(prompt_set)
        adapter = None
        if adapter_key:
            adapter = session.scalar(select(RegisteredModel).where(RegisteredModel.key == adapter_key))
            if adapter is None or adapter.kind != "adapter":
                raise ValidationFailed(f"'{adapter_key}' não é um adaptador registrado.")
            base = adapter.base_model
        else:
            base = session.scalar(select(RegisteredModel).where(RegisteredModel.key == (base_key or "qwen3-0.6b")))
        if base is None or base.provider != "transformers":
            raise ValidationFailed("A avaliação usa o provedor Transformers; escolha um modelo base HF ou um adaptador.")
        if dataset_version_id is not None:
            get_or_404(session, DatasetVersion, dataset_version_id, "Versão de dataset")
        if session.scalar(select(Evaluation).where(Evaluation.status.in_(("queued", "running")))):
            raise ConflictError("Já existe uma avaliação em andamento.")

        training_job_id = None
        if adapter is not None:
            from app.infrastructure.database.models import TrainingJob

            tj = session.scalar(select(TrainingJob).where(TrainingJob.adapter_model_id == adapter.id))
            training_job_id = tj.id if tj else None
        ev = Evaluation(
            name=name,
            base_model_id=base.id,
            adapter_model_id=adapter.id if adapter else None,
            training_job_id=training_job_id,
            prompt_set=prompt_set,
            dataset_version_id=dataset_version_id,
            config={"consistency_samples": consistency_samples, "max_new_tokens": max_new_tokens},
            status="queued",
        )
        session.add(ev)
        session.flush()
        audit(session, "evaluation.create", "evaluation", ev.id, adapter=adapter_key, prompt_set=prompt_set)
        if self._redis is not None:
            commit_and_enqueue(session, self._redis, QUEUE_EVALUATION, "app.workers.tasks.run_evaluation_job", ev, "evaluation")
        return ev

    def set_human_score(self, session: Session, evaluation_id: str, result_id: int, score: int | None) -> EvaluationResult:
        res = get_or_404(session, EvaluationResult, result_id, "Resultado")
        if res.evaluation_id != evaluation_id:
            raise ValidationFailed("Resultado não pertence a esta avaliação.")
        res.human_score = score
        return res
