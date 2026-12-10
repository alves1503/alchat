"""Tokenização para SFT com máscara de loss apenas nas respostas do assistente (Aula 17, ADR-006).

Ideia central: o modelo vê a conversa inteira, mas só é *penalizado* (loss) pelos tokens que ele deveria
produzir — as respostas do assistant e o marcador de fim <|im_end|>. Prever a pergunta do usuário não é
uma habilidade que queremos ensinar.

Como encontramos os tokens do assistente:
1. Renderizamos a conversa com o template de chat oficial do Qwen3 (texto com <|im_start|>…<|im_end|>).
2. Localizamos, por caracteres, cada trecho "<|im_start|>assistant\\n" … "<|im_end|>".
3. Tokenizamos com `return_offsets_mapping=True`: cada token sabe de quais caracteres veio.
4. completion_mask[i] = 1 se o token i começa dentro de um trecho de assistente.

O bloco vazio "<think>\\n\\n</think>\\n\\n" que o template do Qwen3 insere na última resposta faz parte do
prompt na inferência (modo sem raciocínio), então ele também é mascarado (0).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ASSISTANT_START = "<|im_start|>assistant\n"
END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


@dataclass(slots=True)
class TokenizedExample:
    input_ids: list[int]
    completion_mask: list[int]
    truncated: bool

    @property
    def trainable_tokens(self) -> int:
        return sum(self.completion_mask)


def render_conversation(tokenizer: Any, messages: Sequence[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=False, enable_thinking=False
    )


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Intervalos [início, fim) em caracteres das respostas do assistente (incluindo <|im_end|>)."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while (start := text.find(ASSISTANT_START, pos)) != -1:
        content_start = start + len(ASSISTANT_START)
        if text.startswith(EMPTY_THINK, content_start):
            content_start += len(EMPTY_THINK)
        end = text.find(END, content_start)
        end = len(text) if end == -1 else end + len(END)
        spans.append((content_start, end))
        pos = end
    return spans


def tokenize_example(tokenizer: Any, messages: Sequence[dict[str, str]], max_length: int) -> TokenizedExample:
    text = render_conversation(tokenizer, messages)
    spans = assistant_spans(text)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = enc["input_ids"]
    mask = [0] * len(input_ids)
    span_idx = 0
    for i, (char_start, _char_end) in enumerate(enc["offset_mapping"]):
        while span_idx < len(spans) and char_start >= spans[span_idx][1]:
            span_idx += 1
        if span_idx < len(spans) and spans[span_idx][0] <= char_start < spans[span_idx][1]:
            mask[i] = 1
    truncated = len(input_ids) > max_length
    return TokenizedExample(input_ids[:max_length], mask[:max_length], truncated)


def build_tokenized_dataset(tokenizer: Any, records: Sequence[dict[str, Any]], max_length: int) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Tokeniza todos os exemplos e devolve estatísticas úteis para a decisão de max_length."""
    rows: list[dict[str, list[int]]] = []
    stats = {"examples": 0, "truncated": 0, "dropped_no_target": 0, "total_tokens": 0, "trainable_tokens": 0, "max_tokens": 0}
    for rec in records:
        ex = tokenize_example(tokenizer, rec["messages"], max_length)
        stats["examples"] += 1
        stats["truncated"] += int(ex.truncated)
        stats["max_tokens"] = max(stats["max_tokens"], len(ex.input_ids))
        if ex.trainable_tokens == 0:  # truncamento removeu toda a resposta: nada a aprender
            stats["dropped_no_target"] += 1
            continue
        stats["total_tokens"] += len(ex.input_ids)
        stats["trainable_tokens"] += ex.trainable_tokens
        rows.append({"input_ids": ex.input_ids, "completion_mask": ex.completion_mask})
    return rows, stats
