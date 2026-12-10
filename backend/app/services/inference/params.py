"""Validação de parâmetros de geração contra o modelo ativo."""

from __future__ import annotations

from app.core.config import Settings
from app.core.errors import ValidationFailed
from app.domain.entities import GenerationParams


def validate_params(params: GenerationParams, settings: Settings, model_max_context: int | None) -> GenerationParams:
    limit = min(settings.max_context_window, model_max_context or settings.max_context_window)
    errors: list[str] = []
    if params.context_window > limit:
        errors.append(f"context_window={params.context_window} excede o limite configurado/do modelo ({limit}).")
    if params.max_new_tokens >= params.context_window:
        errors.append("max_new_tokens deve ser menor que context_window (o prompt também ocupa a janela).")
    if errors:
        raise ValidationFailed("Parâmetros de geração inválidos.", details=errors)
    return params
