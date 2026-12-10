"""Registro de modelos e adaptadores (Aula 24).

Um adaptador é registrado como `kind=adapter` apontando para o modelo base. Carregar um adaptador =
carregar o base com o provedor Transformers e aplicar o LoRA em memória.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationFailed
from app.infrastructure.database.models import RegisteredModel
from app.repositories.base import audit
from app.services.inference.manager import InferenceManager, ModelSpec


class ModelService:
    def __init__(self, settings: Settings, manager: InferenceManager) -> None:
        self._settings = settings
        self._manager = manager

    def list(self, session: Session) -> list[RegisteredModel]:
        return list(session.scalars(select(RegisteredModel).order_by(RegisteredModel.kind, RegisteredModel.id)))

    def get_by_key(self, session: Session, key: str) -> RegisteredModel:
        model = session.scalar(select(RegisteredModel).where(RegisteredModel.key == key))
        if model is None:
            raise NotFoundError(f"Modelo '{key}' não registrado.")
        return model

    def spec_for(self, session: Session, key: str) -> ModelSpec:
        model = self.get_by_key(session, key)
        if model.kind == "adapter":
            base = model.base_model
            if base is None:
                raise ValidationFailed("Adaptador sem modelo base registrado.")
            if not model.path or not Path(model.path).exists():
                raise ValidationFailed(f"Arquivos do adaptador não encontrados em {model.path}.")
            return ModelSpec(
                key=model.key,
                provider="transformers",
                source=base.source,
                adapter_path=model.path,
                max_context=int(base.parameters.get("context_length") or 0) or None,
            )
        return ModelSpec(
            key=model.key,
            provider=model.provider,
            source=model.source,
            max_context=int(model.parameters.get("context_length") or 0) or None,
        )

    def load(self, session: Session, key: str) -> None:
        spec = self.spec_for(session, key)
        self._manager.start_load(spec)
        audit(session, "model.load", "registered_model", key, provider=spec.provider)

    def unload(self, session: Session) -> None:
        current = self._manager.spec
        self._manager.unload()
        audit(session, "model.unload", "registered_model", current.key if current else None)

    # ------------------------------------------------------------------ adaptadores

    def scan_adapters(self, session: Session) -> list[RegisteredModel]:
        root = self._settings.adapters_dir
        found: list[RegisteredModel] = []
        if not root.exists():
            return found
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            if (child / "adapter_config.json").exists():
                found.append(register_adapter(session, child))
        return found


def register_adapter(session: Session, adapter_dir: Path, *, key: str | None = None, description: str | None = None) -> RegisteredModel:
    """Registra um diretório de adaptador PEFT (treinado aqui ou na nuvem) no catálogo."""
    meta_path = adapter_dir / "alchat_meta.json"
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise ValidationFailed(f"{adapter_dir} não contém adapter_config.json (não é um adaptador PEFT).")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    peft_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_source = meta.get("base_model") or peft_cfg.get("base_model_name_or_path")
    base = session.scalar(
        select(RegisteredModel).where(
            RegisteredModel.source == base_source,
            RegisteredModel.kind == "base",
            RegisteredModel.provider == "transformers",
        )
    )
    if base is None:
        raise ValidationFailed(f"Modelo base '{base_source}' do adaptador não está registrado.")
    key = key or f"adapter-{adapter_dir.name[:8]}"
    existing = session.scalar(
        select(RegisteredModel).where((RegisteredModel.path == str(adapter_dir)) | (RegisteredModel.key == key))
    )
    if existing is not None:
        return existing
    model = RegisteredModel(
        key=key,
        display_name=f"{base.display_name.split(' (')[0]} + LoRA {adapter_dir.name[:8]}",
        provider="transformers",
        kind="adapter",
        source=str(adapter_dir),
        revision=meta.get("created_at"),
        base_model_id=base.id,
        path=str(adapter_dir),
        license=base.license,
        parameters={
            "lora_r": peft_cfg.get("r"),
            "lora_alpha": peft_cfg.get("lora_alpha"),
            "target_modules": peft_cfg.get("target_modules"),
            "metrics": meta.get("metrics"),
            "dataset": meta.get("dataset"),
            "status": meta.get("status"),
            "supports_adapters": False,
        },
        description=description or "Adaptador LoRA treinado no ALCHAT.",
    )
    session.add(model)
    session.flush()
    audit(session, "model.register_adapter", "registered_model", key, path=str(adapter_dir))
    return model
