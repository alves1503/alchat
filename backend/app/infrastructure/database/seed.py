"""Dados iniciais idempotentes: usuário local e catálogo de modelos base.

As informações do Qwen3-0.6B vêm do model card oficial (https://huggingface.co/Qwen/Qwen3-0.6B).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.infrastructure.database.models import RegisteredModel, User

QWEN3_CARD = {
    "parameters_total": "0.6B",
    "parameters_non_embedding": "0.44B",
    "layers": 28,
    "attention_heads_q": 16,
    "attention_heads_kv": 8,
    "context_length": 32768,
    "vocab_size": 151936,
    "recommended_sampling": {
        "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
        "non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    },
}

BASE_MODELS = [
    {
        "key": "qwen3-0.6b",
        "display_name": "Qwen3 0.6B (Transformers)",
        "provider": "transformers",
        "source": "Qwen/Qwen3-0.6B",
        "revision": "main",
        "license": "apache-2.0",
        "parameters": {**QWEN3_CARD, "precision": "fp32/bf16 (sem quantização)", "supports_adapters": True},
        "description": "Pesos originais do Hugging Face executados com PyTorch em CPU. Suporta adaptadores LoRA.",
    },
    {
        "key": "qwen3-0.6b-ollama",
        "display_name": "Qwen3 0.6B (Ollama, Q4_K_M)",
        "provider": "ollama",
        "source": "qwen3:0.6b",
        "revision": None,
        "license": "apache-2.0",
        "parameters": {**QWEN3_CARD, "precision": "GGUF Q4_K_M", "supports_adapters": False},
        "description": "Versão quantizada servida pelo Ollama (requer o perfil 'ollama' do Docker Compose).",
    },
]


def seed(session: Session) -> None:
    if session.scalar(select(User).where(User.username == "local")) is None:
        session.add(User(username="local", display_name="Usuário local"))
    for spec in BASE_MODELS:
        existing = session.scalar(select(RegisteredModel).where(RegisteredModel.key == spec["key"]))
        if existing is None:
            session.add(RegisteredModel(kind="base", **spec))
    session.commit()
