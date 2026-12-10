"""Rate limiting por janela fixa usando Redis (INCR + EXPIRE).

Algoritmo: a chave `rl:{escopo}:{ip}:{minuto}` é incrementada a cada requisição; se passar do limite,
responde 429. É simples e suficiente para um laboratório local. Se o Redis estiver fora do ar, o limite
é ignorado (fail-open) — preferimos manter o chat funcionando e registrar o problema.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request, status

from app.core.logging import get_logger

log = get_logger(__name__)


def rate_limiter(scope: str, limit_getter: Callable[[Any], int]) -> Callable[[Request], None]:
    """`limit_getter` recebe as Settings da aplicação e devolve o limite por minuto."""

    def dependency(request: Request) -> None:
        redis = getattr(request.app.state, "redis", None)
        state = getattr(request.app.state, "alchat", None)
        if state is None:
            return
        limit = limit_getter(state.settings)
        if redis is None or limit <= 0:
            return
        client = request.client.host if request.client else "unknown"
        window = int(time.time() // 60)
        key = f"rl:{scope}:{client}:{window}"
        try:
            pipe = redis.pipeline()
            pipe.incr(key)
            pipe.expire(key, 70)
            count, _ = pipe.execute()
        except Exception:  # noqa: BLE001 — fail-open documentado acima
            log.warning("rate_limit_unavailable", extra={"fields": {"scope": scope}})
            return
        if int(count) > limit:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Limite de {limit} requisições/minuto excedido para '{scope}'.",
            )

    return dependency
