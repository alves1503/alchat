"""Separa o raciocínio (<think>…</think>) da resposta final, em streaming.

O desafio: as marcas podem chegar quebradas entre pedaços ("<thi" + "nk>"). O parser mantém um pequeno
buffer com o sufixo que ainda pode ser o começo de uma marca e só libera texto quando tem certeza.
"""

from __future__ import annotations

from typing import Literal

Kind = Literal["token", "thinking"]
_OPEN, _CLOSE = "<think>", "</think>"


class ThinkingParser:
    def __init__(self, starts_in_thinking: bool = False) -> None:
        self._in_thinking = starts_in_thinking
        self._buffer = ""
        self._answer_started = False

    def feed(self, text: str) -> list[tuple[Kind, str]]:
        self._buffer += text
        out: list[tuple[Kind, str]] = []
        while self._buffer:
            tag = _CLOSE if self._in_thinking else _OPEN
            idx = self._buffer.find(tag)
            if idx >= 0:
                self._emit(out, self._buffer[:idx])
                self._buffer = self._buffer[idx + len(tag) :]
                self._in_thinking = not self._in_thinking
                continue
            # Guarda o maior sufixo que é prefixo da marca (pode completar no próximo pedaço).
            keep = 0
            for k in range(min(len(tag) - 1, len(self._buffer)), 0, -1):
                if tag.startswith(self._buffer[-k:]):
                    keep = k
                    break
            self._emit(out, self._buffer[: len(self._buffer) - keep])
            self._buffer = self._buffer[len(self._buffer) - keep :]
            break
        return out

    def flush(self) -> list[tuple[Kind, str]]:
        out: list[tuple[Kind, str]] = []
        self._emit(out, self._buffer)
        self._buffer = ""
        return out

    def _emit(self, out: list[tuple[Kind, str]], text: str) -> None:
        if not text:
            return
        if self._in_thinking:
            out.append(("thinking", text))
            return
        if not self._answer_started:
            # O Qwen3 coloca "\n\n" depois de </think>; removemos o espaço inicial da resposta.
            text = text.lstrip()
            if not text:
                return
            self._answer_started = True
        out.append(("token", text))
