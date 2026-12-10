"""Treinos, experimentos e avaliações."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from alchat_training.config import HYPERPARAMETER_DOCS, TrainConfig
from app.api.deps import AppState, get_state
from app.api.schemas.training import (
    EvaluationCreateIn,
    EvaluationDetailOut,
    EvaluationOut,
    EvaluationResultOut,
    HumanScoreIn,
    JobLogOut,
    TrainingJobCreateIn,
    TrainingJobDetailOut,
    TrainingJobOut,
    TrainingMetricOut,
)
from app.core.errors import ValidationFailed
from app.core.security import require_admin
from app.infrastructure.database.models import Evaluation, TrainingJob, utcnow
from app.infrastructure.database.session import get_db
from app.repositories.base import get_or_404

router = APIRouter(tags=["training"])


def _eta(job: TrainingJob) -> float | None:
    """ETA só quando calculável: precisa de passos concluídos e total conhecido (nunca estimado no escuro)."""
    if job.status != "running" or not job.started_at or not job.current_step or not job.total_steps:
        return None
    elapsed = (utcnow() - job.started_at).total_seconds()
    per_step = elapsed / job.current_step
    return round(per_step * max(job.total_steps - job.current_step, 0), 1)


def _job_out(job: TrainingJob) -> TrainingJobOut:
    return TrainingJobOut.model_validate(job).model_copy(update={
        "base_model_key": job.base_model.key if job.base_model else None,
        "dataset_name": job.dataset_version.dataset.name if job.dataset_version else None,
        "dataset_version_number": job.dataset_version.version if job.dataset_version else None,
        "adapter_key": job.adapter_model.key if job.adapter_model else None,
        "eta_seconds": _eta(job),
    })


# --------------------------------------------------------------------------- treino


@router.get("/training/hyperparameters")
def hyperparameters() -> dict[str, Any]:
    return {"defaults": TrainConfig().to_dict(), "docs": HYPERPARAMETER_DOCS}


@router.get("/training/jobs", response_model=list[TrainingJobOut])
def list_jobs(limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    jobs = db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(limit))
    return [_job_out(j) for j in jobs]


@router.post("/training/jobs", response_model=TrainingJobOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def create_job(body: TrainingJobCreateIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    job = state.training.create_job(db, body.name, body.base_model_key, body.dataset_version_id, body.hyperparameters, body.notes)
    db.flush()
    db.refresh(job)
    return _job_out(job)


@router.get("/training/jobs/{job_id}", response_model=TrainingJobDetailOut)
def get_job(job_id: str, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    job = get_or_404(db, TrainingJob, job_id, "Treino")
    return TrainingJobDetailOut(
        **_job_out(job).model_dump(),
        metrics=[TrainingMetricOut.model_validate(m) for m in state.training.metrics(db, job_id)],
        logs=[JobLogOut.model_validate(l) for l in state.training.logs(db, "training", job_id)],
    )


@router.post("/training/jobs/{job_id}/cancel", response_model=TrainingJobOut, dependencies=[Depends(require_admin)])
def cancel_job(job_id: str, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return _job_out(state.training.cancel(db, job_id))


# --------------------------------------------------------------------------- experimentos


def _experiment_row(job: TrainingJob, evaluations: list[Evaluation]) -> dict[str, Any]:
    hp = job.hyperparameters or {}
    return {
        "id": job.id,
        "name": job.name,
        "status": job.status,
        "date": job.created_at.isoformat() if isinstance(job.created_at, datetime) else None,
        "base_model": job.base_model.source if job.base_model else None,
        "dataset": job.dataset_version.dataset.name if job.dataset_version else None,
        "dataset_version": job.dataset_version.version if job.dataset_version else None,
        "dataset_checksum": job.dataset_version.checksum if job.dataset_version else None,
        "hyperparameters": hp,
        "hardware": job.hardware,
        "metrics": {k: job.summary.get(k) for k in ("train_loss", "eval_loss", "eval_perplexity", "train_runtime_s", "trainable_params", "global_step") if job.summary},
        "adapter_key": job.adapter_model.key if job.adapter_model else None,
        "evaluations": [{"id": e.id, "name": e.name, "status": e.status, "summary": e.summary} for e in evaluations],
    }


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    jobs = list(db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc())))
    evals = list(db.scalars(select(Evaluation).where(Evaluation.training_job_id.is_not(None))))
    return [_experiment_row(j, [e for e in evals if e.training_job_id == j.id]) for j in jobs]


@router.get("/experiments/compare")
def compare_experiments(ids: str = Query(..., description="IDs separados por vírgula"), db: Session = Depends(get_db)) -> dict[str, Any]:
    id_list = [i.strip() for i in ids.split(",") if i.strip()][:6]
    if len(id_list) < 2:
        raise ValidationFailed("Informe ao menos 2 experimentos para comparar.")
    jobs = [get_or_404(db, TrainingJob, i, "Experimento") for i in id_list]
    evals = list(db.scalars(select(Evaluation).where(Evaluation.training_job_id.in_(id_list))))
    rows = [_experiment_row(j, [e for e in evals if e.training_job_id == j.id]) for j in jobs]
    # Destaca apenas os hiperparâmetros que diferem entre os experimentos.
    keys = sorted({k for r in rows for k in r["hyperparameters"]})
    differing = [k for k in keys if len({str(r["hyperparameters"].get(k)) for r in rows}) > 1]
    return {"experiments": rows, "differing_hyperparameters": differing}


# --------------------------------------------------------------------------- avaliações


@router.get("/evaluations/prompt-sets")
def prompt_sets(state: AppState = Depends(get_state)) -> list[str]:
    return state.evaluations.prompt_sets()


@router.get("/evaluations", response_model=list[EvaluationOut])
def list_evaluations(db: Session = Depends(get_db)):
    return list(db.scalars(select(Evaluation).order_by(Evaluation.created_at.desc()).limit(100)))


@router.post("/evaluations", response_model=EvaluationOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def create_evaluation(body: EvaluationCreateIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return state.evaluations.create(
        db, body.name, body.adapter_key, body.base_model_key, body.prompt_set, body.dataset_version_id,
        body.consistency_samples, body.max_new_tokens,
    )


@router.get("/evaluations/{evaluation_id}", response_model=EvaluationDetailOut)
def get_evaluation(evaluation_id: str, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    ev = get_or_404(db, Evaluation, evaluation_id, "Avaliação")
    return EvaluationDetailOut(
        **EvaluationOut.model_validate(ev).model_dump(),
        results=[EvaluationResultOut.model_validate(r) for r in sorted(ev.results, key=lambda r: (r.prompt_id, r.variant))],
        logs=[JobLogOut.model_validate(l) for l in state.training.logs(db, "evaluation", evaluation_id)],
    )


@router.patch("/evaluations/{evaluation_id}/results/{result_id}", response_model=EvaluationResultOut, dependencies=[Depends(require_admin)])
def score_result(evaluation_id: str, result_id: int, body: HumanScoreIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return state.evaluations.set_human_score(db, evaluation_id, result_id, body.human_score)
