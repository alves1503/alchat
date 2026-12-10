"""Testes unitários de componentes puros (sem HTTP)."""

from __future__ import annotations

import pytest

from alchat_training.config import TrainConfig
from alchat_training.data import checksum_records, parse_records, split_train_validation, validate_example
from alchat_training.evaluation import auto_score, consistency, run_checks
from alchat_training.tokenization import assistant_spans
from app.domain.entities import ChatMessage, GenerationParams, RetrievedChunk
from app.services.agents.tools import ToolError, default_registry
from app.services.inference.thinking import ThinkingParser
from app.services.memory.context import TokenBudgetContextManager
from app.services.rag.chunking import chunk_text


# ----------------------------------------------------------------------------- thinking parser

def _run(parser: ThinkingParser, pieces: list[str]) -> tuple[str, str]:
    out = [e for p in pieces for e in parser.feed(p)] + parser.flush()
    return "".join(t for k, t in out if k == "token"), "".join(t for k, t in out if k == "thinking")


def test_thinking_parser_handles_tags_split_across_chunks():
    answer, thinking = _run(ThinkingParser(), ["<thi", "nk>\nraciocí", "nio\n</th", "ink>\n\nResposta", " final"])
    assert thinking.strip() == "raciocínio"
    assert answer == "Resposta final"


def test_thinking_parser_plain_text_passthrough():
    answer, thinking = _run(ThinkingParser(), ["Olá", ", mundo <b>"])
    assert answer == "Olá, mundo <b>" and thinking == ""


# ----------------------------------------------------------------------------- dados

def test_validate_example_rules():
    ok = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
    assert validate_example(ok) == []
    assert validate_example({"messages": []})
    assert any("assistant" in e for e in validate_example({"messages": [{"role": "user", "content": "u"}]}))
    assert any("alternar" in e for e in validate_example({"messages": [
        {"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]}))
    assert any("role" in e for e in validate_example({"messages": [{"role": "bot", "content": "x"}]}))
    assert validate_example("texto")


def test_parse_records_json_and_jsonl():
    assert len(parse_records('[{"messages": []}, {"messages": []}]')) == 2
    assert len(parse_records('{"messages": []}\n{"messages": []}\n', "x.jsonl")) == 2
    with pytest.raises(ValueError):
        parse_records('{"messages": []}\n{quebrado', "x.jsonl")


def test_split_is_reproducible_and_keeps_validation():
    recs = [{"i": i} for i in range(10)]
    a = split_train_validation(recs, 0.2, seed=1)
    b = split_train_validation(recs, 0.2, seed=1)
    assert a == b and len(a[1]) == 2
    assert split_train_validation(recs[:2], 0.1, seed=1)[1]  # ao menos 1 na validação
    assert checksum_records(a[0]) != checksum_records(a[1])


def test_train_config_validation():
    assert TrainConfig.from_dict({"lora_r": 16}).lora_r == 16
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"epochs": 0})
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"desconhecido": 1})


# ----------------------------------------------------------------------------- máscara de SFT

def test_assistant_spans_on_qwen_chat_format():
    text = (
        "<|im_start|>user\nOi<|im_end|>\n"
        "<|im_start|>assistant\nOlá!<|im_end|>\n"
        "<|im_start|>user\nTudo bem?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nSim.<|im_end|>\n"
    )
    spans = [text[a:b] for a, b in assistant_spans(text)]
    assert spans == ["Olá!<|im_end|>", "Sim.<|im_end|>"]  # bloco <think> vazio fica fora da loss


# ----------------------------------------------------------------------------- contexto

def test_context_manager_drops_oldest_history_to_fit_budget():
    count = lambda msgs, _t: sum(len(m.content.split()) for m in msgs)  # noqa: E731
    ctx = TokenBudgetContextManager(count)
    history = [ChatMessage("user", "a " * 10), ChatMessage("assistant", "b " * 10),
               ChatMessage("user", "c " * 10), ChatMessage("assistant", "d " * 10)]
    params = GenerationParams(context_window=40, max_new_tokens=5)  # orçamento = 35
    msgs = ctx.build("sys", history, "pergunta", params)
    assert [m.role for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1].content.startswith("c")  # manteve o par mais recente


def test_context_manager_includes_rag_sources_and_trims_when_needed():
    count = lambda msgs, _t: sum(len(m.content) for m in msgs)  # noqa: E731
    ctx = TokenBudgetContextManager(count)
    chunks = [RetrievedChunk("d", "doc.txt", i, "x" * 100, 0.9 - i / 10) for i in range(3)]
    msgs = ctx.build("sys", [], "q", GenerationParams(context_window=500, max_new_tokens=100), chunks)
    assert "[1] (doc.txt" in msgs[0].content
    assert 0 < len(ctx.used_sources) < 3  # trechos menos relevantes descartados para caber


def test_context_manager_errors_when_message_alone_is_too_big():
    ctx = TokenBudgetContextManager(lambda msgs, _t: 10_000)
    with pytest.raises(ValueError):
        ctx.build(None, [], "x", GenerationParams(context_window=512, max_new_tokens=100))


# ----------------------------------------------------------------------------- RAG

def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"Frase número {i} sobre embeddings e vetores." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # overlap: o começo de cada chunk aparece no fim do anterior
    assert chunks[1][:20] in chunks[0]


def test_chunk_text_validates_arguments():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)
    assert chunk_text("   ") == []


# ----------------------------------------------------------------------------- avaliação

def test_run_checks_and_scores():
    checks = run_checks("- um\n- dois\n- três", {"regex": r"^\s*-", "max_words": 10, "must_contain": ["dois"]})
    assert all(checks.values()) and auto_score(checks) == 1.0
    checks = run_checks("", {"must_contain": ["x"]})
    assert auto_score(checks) == 0.0
    assert consistency(["a b c", "a b c"]) == 1.0
    assert consistency(["a b", "c d"]) == 0.0
    assert consistency(["só uma"]) is None


# ----------------------------------------------------------------------------- ferramentas

def test_tool_registry_safe_calculator():
    reg = default_registry()
    assert reg.call("calculator", {"expression": "(17 * 3) + 2"}) == "53"
    assert reg.definitions()[0]["function"]["name"] == "calculator"
    for bad in ("__import__('os').system('ls')", "open('x')", "2 ** 1000"):
        with pytest.raises(ToolError):
            reg.call("calculator", {"expression": bad})
    with pytest.raises(ToolError):
        reg.call("calculator", {"expression": "1", "extra": 1})
    with pytest.raises(ToolError):
        reg.call("shell", {})
