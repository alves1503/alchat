"""Avaliação de modelos: checagens determinísticas, consistência e perplexidade (Aula 21).

Limitações (também exibidas na interface):
- As checagens verificam FORMA (contém termo X, tamanho máximo, regex) — não verificam se a resposta está
  correta ou é útil. Por isso existe a nota humana.
- Consistência mede similaridade lexical entre amostras, não equivalência semântica.
- Perplexidade só é comparável entre modelos com o MESMO tokenizer (base e adaptador compartilham) e no
  MESMO texto. Ela mede o quanto o modelo "esperava" as respostas de referência, não qualidade absoluta.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from alchat_training.tokenization import tokenize_example


def run_checks(output: str, spec: dict[str, Any]) -> dict[str, bool]:
    """Aplica as checagens declaradas no prompt set. Cada chave é independente."""
    text = output.strip()
    lower = text.lower()
    results: dict[str, bool] = {}
    for term in spec.get("must_contain", []):
        results[f"contém '{term}'"] = term.lower() in lower
    for term in spec.get("must_not_contain", []):
        results[f"não contém '{term}'"] = term.lower() not in lower
    if (max_words := spec.get("max_words")) is not None:
        results[f"≤ {max_words} palavras"] = len(text.split()) <= int(max_words)
    if (min_words := spec.get("min_words")) is not None:
        results[f"≥ {min_words} palavras"] = len(text.split()) >= int(min_words)
    if pattern := spec.get("regex"):
        results[f"regex {pattern}"] = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE) is not None
    if spec.get("starts_with"):
        results[f"começa com '{spec['starts_with']}'"] = lower.startswith(spec["starts_with"].lower())
    if spec.get("non_empty", True):
        results["não vazia"] = bool(text)
    return results


def auto_score(checks: dict[str, bool]) -> float | None:
    return round(sum(checks.values()) / len(checks), 3) if checks else None


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def consistency(samples: Sequence[str]) -> float | None:
    """Média da similaridade de Jaccard entre pares de amostras (1 = idênticas em vocabulário)."""
    if len(samples) < 2:
        return None
    sims = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            a, b = _tokens(samples[i]), _tokens(samples[j])
            sims.append(len(a & b) / len(a | b) if a | b else 1.0)
    return round(sum(sims) / len(sims), 3)


def perplexity(model: Any, tokenizer: Any, records: Sequence[dict[str, Any]], max_length: int = 512) -> dict[str, Any]:
    """PPL = exp( média da NLL nos tokens de resposta do assistente ).

    Fórmula: PPL = exp( −(1/N) Σ log p(x_i | x_<i) ), somando apenas onde completion_mask = 1.
    """
    import torch

    total_nll, total_tokens = 0.0, 0
    model.eval()
    for rec in records:
        ex = tokenize_example(tokenizer, rec["messages"], max_length)
        if ex.trainable_tokens == 0:
            continue
        input_ids = torch.tensor([ex.input_ids])
        labels = input_ids.clone()
        mask = torch.tensor([ex.completion_mask]).bool()
        labels[~mask] = -100
        with torch.inference_mode():
            out = model(input_ids=input_ids, labels=labels)
        n = int(mask[:, 1:].sum())  # o 1º token não tem predição (shift)
        total_nll += float(out.loss) * n
        total_tokens += n
    if total_tokens == 0:
        return {"perplexity": None, "tokens": 0, "reason": "nenhum token de resposta avaliável"}
    mean_nll = total_nll / total_tokens
    return {"perplexity": round(math.exp(mean_nll), 3), "mean_nll": round(mean_nll, 4), "tokens": total_tokens}
