"""Entrypoint do worker RQ.

Uso (dentro do container):  python -m app.workers.worker [fila ...]
Sem argumentos escuta todas as filas, na ordem de prioridade: ingestion > evaluation > training.

Usamos `SimpleWorker` (executa o job no próprio processo, sem fork): o fork duplicaria a referência a
modelos grandes e, no Windows/WSL, fork + PyTorch com várias threads é fonte conhecida de travamentos.
"""

from __future__ import annotations

import sys

from rq import SimpleWorker

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.infrastructure.database.session import init_engine
from app.infrastructure.redis.client import ALL_QUEUES, QUEUE_EVALUATION, QUEUE_INGESTION, QUEUE_TRAINING, get_queue, get_redis

log = get_logger(__name__)


def main(argv: list[str]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    init_engine()
    names = argv or [QUEUE_INGESTION, QUEUE_EVALUATION, QUEUE_TRAINING]
    unknown = set(names) - set(ALL_QUEUES)
    if unknown:
        raise SystemExit(f"Filas desconhecidas: {unknown}")
    redis = get_redis()
    queues = [get_queue(n, redis) for n in names]
    log.info("worker_starting", extra={"fields": {"queues": names}})
    SimpleWorker(queues, connection=redis).work(with_scheduler=False)


if __name__ == "__main__":
    main(sys.argv[1:])
