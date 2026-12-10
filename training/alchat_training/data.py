"""Formato e validação de exemplos de SFT (Aula 16).

Formato aceito (um exemplo por linha em JSONL, ou lista em JSON):

    {"messages": [
        {"role": "system", "content": "..."},        # opcional, apenas na primeira posição
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]}

Regras de validação e por que existem:
- Papéis válidos: system/user/assistant — o template do Qwen3 só conhece esses (tool fica para depois).
- Deve haver ao menos uma resposta de assistant: é sobre ela que a loss é calculada; sem ela o exemplo
  não ensina nada.
- A última mensagem deve ser do assistant: um user no final seria uma pergunta sem resposta (desperdício).
- user e assistant alternam: o modelo aprende o padrão de diálogo que verá na inferência.
- Conteúdo não vazio e com limite de tamanho: exemplos vazios geram ruído; gigantes seriam truncados.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

VALID_ROLES = {"system", "user", "assistant"}
MAX_CONTENT_CHARS = 20_000


def validate_example(example: Any) -> list[str]:
    """Retorna a lista de erros (vazia = válido). Nunca lança exceção para entradas malformadas."""
    errors: list[str] = []
    if not isinstance(example, dict):
        return ["O exemplo deve ser um objeto JSON."]
    messages = example.get("messages")
    if not isinstance(messages, list) or not messages:
        return ["Campo 'messages' ausente ou vazio (deve ser uma lista)."]

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"messages[{i}] deve ser um objeto.")
            continue
        role, content = msg.get("role"), msg.get("content")
        if role not in VALID_ROLES:
            errors.append(f"messages[{i}].role inválido: {role!r} (use system, user ou assistant).")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"messages[{i}].content deve ser texto não vazio.")
        elif len(content) > MAX_CONTENT_CHARS:
            errors.append(f"messages[{i}].content excede {MAX_CONTENT_CHARS} caracteres.")
        extra = set(msg) - {"role", "content"}
        if extra:
            errors.append(f"messages[{i}] tem campos não suportados: {sorted(extra)}.")
        if role == "system" and i != 0:
            errors.append("Mensagem 'system' só é permitida na primeira posição.")
    if errors:
        return errors

    roles = [m["role"] for m in messages if m["role"] != "system"]
    if "assistant" not in roles:
        errors.append("O exemplo precisa de pelo menos uma resposta 'assistant'.")
    if roles and roles[-1] != "assistant":
        errors.append("A última mensagem deve ser do 'assistant'.")
    if roles and roles[0] != "user":
        errors.append("A conversa deve começar com 'user' (após o system opcional).")
    for a, b in zip(roles, roles[1:]):
        if a == b:
            errors.append("Os papéis 'user' e 'assistant' devem alternar.")
            break
    return errors


def parse_records(raw: str, filename: str = "") -> list[Any]:
    """Aceita JSONL (um objeto por linha) ou JSON (lista de objetos ou {"data": [...]})."""
    text = raw.strip()
    if not text:
        return []
    is_jsonl = filename.lower().endswith(".jsonl") or (text.startswith("{") and "\n{" in text)
    if is_jsonl:
        records = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Linha {line_no}: JSON inválido ({exc.msg}).") from exc
        return records
    data = json.loads(text)
    if isinstance(data, dict) and "messages" in data:
        return [data]
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    if isinstance(data, list):
        return data
    raise ValueError("JSON deve ser uma lista de exemplos, um exemplo único ou {\"data\": [...]}.")


def split_train_validation(
    records: Sequence[dict[str, Any]], validation_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Embaralha com semente fixa (reprodutível) e separa a validação.

    Com poucos exemplos garantimos ao menos 1 na validação (se ratio > 0 e houver ≥ 2 exemplos),
    senão não haveria como medir generalização.
    """
    items = list(records)
    random.Random(seed).shuffle(items)
    if validation_ratio <= 0 or len(items) < 2:
        return items, []
    n_val = max(1, round(len(items) * validation_ratio))
    n_val = min(n_val, len(items) - 1)
    return items[n_val:], items[:n_val]


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def checksum_records(records: Iterable[dict[str, Any]]) -> str:
    """SHA-256 do conteúdo canônico — identifica exatamente quais dados treinaram um adaptador."""
    h = hashlib.sha256()
    for rec in records:
        h.update(json.dumps(rec, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
