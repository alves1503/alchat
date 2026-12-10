from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.api.schemas.common import ORMModel


class TrainingJobCreateIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    base_model_key: str = "qwen3-0.6b"
    dataset_version_id: int
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = Field(None, max_length=2000)


class TrainingMetricOut(ORMModel):
    step: int
    epoch: float | None
    loss: float | None
    eval_loss: float | None
    learning_rate: float | None
    grad_norm: float | None


class JobLogOut(ORMModel):
    id: int
    level: str
    message: str
    created_at: datetime


class TrainingJobOut(ORMModel):
    id: str
    name: str
    status: str
    base_model_id: int
    dataset_version_id: int
    hyperparameters: dict[str, Any]
    current_epoch: float | None
    current_step: int | None
    total_steps: int | None
    last_loss: float | None
    last_eval_loss: float | None
    learning_rate: float | None
    hardware: dict[str, Any]
    summary: dict[str, Any]
    output_dir: str | None
    adapter_model_id: int | None
    error: str | None
    notes: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    # Enriquecidos pela rota:
    base_model_key: str | None = None
    dataset_name: str | None = None
    dataset_version_number: int | None = None
    adapter_key: str | None = None
    eta_seconds: float | None = None


class TrainingJobDetailOut(TrainingJobOut):
    metrics: list[TrainingMetricOut]
    logs: list[JobLogOut]


class EvaluationCreateIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    adapter_key: str | None = None
    base_model_key: str | None = None
    prompt_set: str = Field("default", max_length=64)
    dataset_version_id: int | None = None
    consistency_samples: int = Field(2, ge=0, le=5)
    max_new_tokens: int = Field(160, ge=16, le=1024)


class EvaluationResultOut(ORMModel):
    id: int
    prompt_id: str
    variant: str
    prompt: str
    output: str
    latency_ms: int | None
    completion_tokens: int | None
    checks: dict[str, Any]
    auto_score: float | None
    consistency: float | None
    human_score: int | None


class EvaluationOut(ORMModel):
    id: str
    name: str
    status: str
    base_model_id: int
    adapter_model_id: int | None
    training_job_id: str | None
    prompt_set: str
    dataset_version_id: int | None
    config: dict[str, Any]
    summary: dict[str, Any]
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class EvaluationDetailOut(EvaluationOut):
    results: list[EvaluationResultOut]
    logs: list[JobLogOut]


class HumanScoreIn(BaseModel):
    human_score: int | None = Field(None, ge=1, le=5)
