"""Cliente Redis e filas RQ.

Três filas separadas permitem dedicar workers diferentes a cada tipo de trabalho — por exemplo, um
worker numa máquina com GPU escutando apenas `training` (Aula 27).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from redis import Redis
from rq import Queue
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import ServiceUnavailableError

QUEUE_TRAINING = "training"
QUEUE_EVALUATION = "evaluation"
QUEUE_INGESTION = "ingestion"
ALL_QUEUES = (QUEUE_TRAINING, QUEUE_EVALUATION, QUEUE_INGESTION)

# Timeouts generosos: treino em CPU pode levar horas.
JOB_TIMEOUTS = {QUEUE_TRAINING: 12 * 3600, QUEUE_EVALUATION: 4 * 3600, QUEUE_INGESTION: 1800}


@lru_cache
def get_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url, socket_connect_timeout=3, socket_timeout=10)


def get_queue(name: str, connection: Redis | None = None) -> Queue:
    return Queue(name, connection=connection or get_redis(), default_timeout=JOB_TIMEOUTS.get(name, 3600))


def cancel_key(job_type: str, job_id: str) -> str:
    """Flag de cancelamento cooperativo: a API grava, o worker consulta entre passos."""
    return f"cancel:{job_type}:{job_id}"


def commit_and_enqueue(session: Session, redis: Redis, queue: str, func: str, entity: Any, prefix: str) -> None:
    """Grava a linha no banco ANTES de enfileirar.

    Se o job fosse enfileirado só após um `flush`, o worker poderia consumi-lo antes do commit da
    requisição e não encontrar a linha (condição de corrida observada na prática). O id do job RQ é
    determinístico (`<prefixo>-<id>`), então pode ser salvo antes. Se a fila falhar, a linha vira
    `failed` com o motivo, em vez de ficar "na fila" para sempre.
    """
    job_id = f"{prefix}-{entity.id}"
    if hasattr(type(entity), "rq_job_id"):  # documentos de RAG não guardam o id do job
        entity.rq_job_id = job_id
    session.commit()
    try:
        get_queue(queue, redis).enqueue(func, entity.id, job_id=job_id)
    except Exception as exc:  # noqa: BLE001
        entity.status = "failed"
        entity.error = f"Não foi possível enfileirar o job: {exc}"
        session.commit()
        raise ServiceUnavailableError("Fila de jobs (Redis) indisponível.") from exc
