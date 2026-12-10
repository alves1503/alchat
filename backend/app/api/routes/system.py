"""Saúde e métricas (Aula 36).

Regra: toda métrica é real (medida ou consultada) ou explicitamente `null` com um motivo em
`unavailable`. Nada é estimado para "preencher" o dashboard.
"""

from __future__ import annotations

import os
import time
from typing import Any

import psutil
from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.deps import AppState, get_state
from app.infrastructure.database.models import Conversation, InferenceLog, Message, RagDocument, TrainingJob, utcnow
from app.infrastructure.database.session import get_db, get_engine

router = APIRouter(prefix="/system", tags=["system"])
_STARTED = time.time()


@router.get("/health/live")
def live() -> dict[str, str]:
    """Liveness: o processo responde. Usado pelo healthcheck do Docker."""
    return {"status": "ok"}


def _check(fn) -> dict[str, Any]:  # noqa: ANN001
    started = time.perf_counter()
    try:
        detail = fn()
        return {"ok": True, "latency_ms": round((time.perf_counter() - started) * 1000, 1), "detail": detail}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "latency_ms": None, "detail": f"{type(exc).__name__}: {exc}"[:300]}


def _health(state: AppState) -> dict[str, Any]:
    def mysql() -> str:
        with get_engine().connect() as conn:
            return str(conn.execute(text("SELECT VERSION()")).scalar())

    def redis() -> str:
        if state.redis is None:
            raise RuntimeError("Redis não configurado")
        state.redis.ping()
        return str(state.redis.info("server").get("redis_version"))

    def qdrant() -> str:
        if not state.vector_store.healthy():
            raise RuntimeError("Qdrant inacessível")
        return f"{state.vector_store.count()} vetores"

    def worker() -> str:
        from rq import Worker

        if state.redis is None:
            raise RuntimeError("Redis não configurado")
        workers = Worker.all(connection=state.redis)
        if not workers:
            raise RuntimeError("Nenhum worker ativo — treinos e ingestão ficarão na fila.")
        return ", ".join(f"{w.name}:{w.get_state()}" for w in workers)

    def ollama() -> str:
        version = state.ollama.version() if state.ollama else None
        if version is None:
            raise RuntimeError("Ollama não está rodando (opcional: docker compose --profile ollama up -d)")
        return f"v{version}"

    services = {
        "mysql": _check(mysql),
        "redis": _check(redis),
        "qdrant": _check(qdrant),
        "worker": _check(worker),
        "ollama": _check(ollama),
    }
    required = ("mysql", "redis", "qdrant")
    overall = "ok" if all(services[s]["ok"] for s in required) else "degraded"
    return {"status": overall, "services": services, "optional": ["worker", "ollama"]}


@router.get("/health")
async def health(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return await run_in_threadpool(_health, state)


@router.get("/metrics")
def metrics(state: AppState = Depends(get_state), db: Session = Depends(get_db)) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    unavailable: dict[str, str] = {}

    agg = db.execute(
        select(
            func.count(InferenceLog.id),
            func.avg(InferenceLog.latency_ms),
            func.avg(InferenceLog.ttft_ms),
            func.avg(InferenceLog.tokens_per_second),
            func.sum(InferenceLog.completion_tokens),
            func.sum(InferenceLog.prompt_tokens),
        ).where(InferenceLog.status.in_(("complete", "interrupted")))
    ).one()
    count, avg_latency, avg_ttft, avg_tps, total_completion, total_prompt = agg
    errors = db.scalar(select(func.count(InferenceLog.id)).where(InferenceLog.status == "error")) or 0
    if not count:
        unavailable["inference"] = "Nenhuma inferência registrada ainda."

    recent = db.scalars(select(InferenceLog).order_by(InferenceLog.id.desc()).limit(30))
    history = [
        {
            "id": r.id, "created_at": r.created_at.isoformat(), "model_key": r.model_key, "provider": r.provider,
            "status": r.status, "latency_ms": r.latency_ms, "ttft_ms": r.ttft_ms,
            "tokens_per_second": r.tokens_per_second, "completion_tokens": r.completion_tokens,
            "prompt_tokens": r.prompt_tokens, "used_rag": r.used_rag,
        }
        for r in recent
    ]
    jobs = db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(5))
    model_status = state.manager.status()
    if model_status["status"] != "loaded":
        unavailable["model_memory"] = "Nenhum modelo carregado."
    unavailable["gpu"] = "Sem GPU dedicada nesta máquina (inferência em CPU)."

    return {
        "generated_at": utcnow().isoformat(),
        "uptime_s": round(time.time() - _STARTED, 1),
        "model": model_status,
        "system": {
            "ram_total_bytes": vm.total,
            "ram_available_bytes": vm.available,
            "ram_percent": vm.percent,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "cpu_count": psutil.cpu_count(),
            "backend_rss_bytes": proc.memory_info().rss,
            "scope": "Valores do container/VM Docker, não do Windows hospedeiro.",
        },
        "inference": {
            "count": int(count or 0),
            "errors": int(errors),
            "avg_latency_ms": round(float(avg_latency), 1) if avg_latency is not None else None,
            "avg_ttft_ms": round(float(avg_ttft), 1) if avg_ttft is not None else None,
            "avg_tokens_per_second": round(float(avg_tps), 2) if avg_tps is not None else None,
            "total_completion_tokens": int(total_completion or 0),
            "total_prompt_tokens": int(total_prompt or 0),
            "history": history,
        },
        "counts": {
            "conversations": db.scalar(select(func.count(Conversation.id))) or 0,
            "messages": db.scalar(select(func.count(Message.id))) or 0,
            "rag_documents": db.scalar(select(func.count(RagDocument.id))) or 0,
            "rag_vectors": state.vector_store.count(),
        },
        "training": [
            {"id": j.id, "name": j.name, "status": j.status, "last_loss": j.last_loss, "last_eval_loss": j.last_eval_loss,
             "created_at": j.created_at.isoformat(), "current_step": j.current_step, "total_steps": j.total_steps}
            for j in jobs
        ],
        "unavailable": unavailable,
    }
