"""Controle de acesso a endpoints administrativos (ADR-007).

Comparação em tempo constante (`hmac.compare_digest`) evita ataques de timing.
Chaves de exemplo ("change-me", o placeholder do .env.example) são rejeitadas fora do ambiente de teste:
esquecer de trocar a chave não pode deixar os endpoints administrativos abertos com um valor público.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from app.core.config import get_settings

_PLACEHOLDERS = frozenset({"change-me", "troque-esta-chave", ""})


def require_admin(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    settings = get_settings()
    expected = settings.admin_api_key.get_secret_value()
    if expected in _PLACEHOLDERS and settings.environment != "test":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "ADMIN_API_KEY não configurada.")
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Chave administrativa ausente ou inválida (cabeçalho X-API-Key).",
        )
