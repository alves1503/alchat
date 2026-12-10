"""Testes de integração contra a stack real (modelo Qwen3, tokenizer real, MySQL, Redis, Qdrant).

Execução (dentro do container do backend, com a stack no ar):

    docker compose exec backend pytest -m integration tests_integration -q

Requisitos: o modelo `qwen3-0.6b` já baixado no volume de modelos. Estes testes fazem inferência REAL:
levam de dezenas de segundos a alguns minutos em CPU.
"""

from __future__ import annotations

import json
import os

import httpx
import pytest

pytestmark = pytest.mark.integration
API = os.environ.get("ALCHAT_API_URL", "http://localhost:8000/api/v1")
ADMIN = {"X-API-Key": os.environ.get("ADMIN_API_KEY", "")}


def test_compatibility_qwen3_transformers():
    """Verifica, em vez de presumir, que a versão instalada do Transformers reconhece o Qwen3."""
    import transformers
    from packaging.version import Version
    from transformers import AutoConfig

    assert Version(transformers.__version__) >= Version("4.51.0")
    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B", cache_dir="/models/hf")
    assert cfg.model_type == "qwen3"
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads) == (28, 16, 8)


def test_completion_mask_with_real_qwen3_tokenizer():
    """A máscara de loss deve cobrir exatamente a resposta do assistente + <|im_end|>."""
    from transformers import AutoTokenizer

    from alchat_training.tokenization import tokenize_example

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", cache_dir="/models/hf")
    messages = [
        {"role": "system", "content": "Seja breve."},
        {"role": "user", "content": "Oi"},
        {"role": "assistant", "content": "Olá! Tudo bem?"},
        {"role": "user", "content": "O que é LoRA?"},
        {"role": "assistant", "content": "Uma técnica de ajuste eficiente."},
    ]
    ex = tokenize_example(tok, messages, max_length=512)
    target = tok.decode([t for t, m in zip(ex.input_ids, ex.completion_mask, strict=True) if m])
    assert target == "Olá! Tudo bem?<|im_end|>Uma técnica de ajuste eficiente.<|im_end|>"
    ignored = tok.decode([t for t, m in zip(ex.input_ids, ex.completion_mask, strict=True) if not m])
    assert "O que é LoRA?" in ignored and "<think>" in ignored  # prompt e bloco think vazio fora da loss


def _ensure_model_loaded():
    st = httpx.get(f"{API}/models/status", timeout=10).json()
    if st["status"] != "loaded":
        httpx.post(f"{API}/models/load", json={"key": "qwen3-0.6b"}, headers=ADMIN, timeout=10).raise_for_status()
        import time

        for _ in range(300):
            st = httpx.get(f"{API}/models/status", timeout=10).json()
            if st["status"] != "loading":
                break
            time.sleep(2)
    assert st["status"] == "loaded", st


def test_real_streaming_chat_and_persistence():
    _ensure_model_loaded()
    body = {"content": "Responda apenas com o número: quanto é 2 + 3?", "stream": True,
            "params": {"temperature": 0, "max_new_tokens": 20}}
    events = []
    with httpx.stream("POST", f"{API}/chat/completions", json=body, timeout=300) as r:
        r.raise_for_status()
        buf = ""
        for chunk in r.iter_text():
            buf += chunk
            while "\n\n" in buf:
                block, buf = buf.split("\n\n", 1)
                lines = dict(line.split(": ", 1) for line in block.splitlines())
                events.append((lines["event"], json.loads(lines["data"])))
    kinds = [k for k, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done", kinds
    answer = "".join(d["text"] for k, d in events if k == "token")
    assert "5" in answer
    done = events[-1][1]
    assert done["usage"]["completion_tokens"] > 0 and done["tokens_per_second"] > 0

    conv = httpx.get(f"{API}/conversations/{events[0][1]['conversation_id']}", timeout=10).json()
    assert conv["messages"][-1]["content"].strip() == answer.strip()
    assert conv["messages"][-1]["status"] == "complete"


def test_generation_params_change_output_length():
    _ensure_model_loaded()
    r = httpx.post(f"{API}/chat/completions", json={
        "content": "Escreva um parágrafo sobre redes neurais.", "stream": False,
        "params": {"temperature": 0, "max_new_tokens": 8}}, timeout=300).json()
    assert r["usage"]["completion_tokens"] == 8
    assert r["usage"]["finish_reason"] == "length"


def test_health_all_required_services():
    h = httpx.get(f"{API}/system/health", timeout=30).json()
    for svc in ("mysql", "redis", "qdrant", "worker"):
        assert h["services"][svc]["ok"], (svc, h["services"][svc])
