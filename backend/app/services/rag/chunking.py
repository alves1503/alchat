"""Extração de texto e divisão em chunks (Aula 29).

Estratégia "recursiva" explícita (a mesma ideia de bibliotecas populares, sem a dependência):
1. Normaliza espaços.
2. Tenta separar por parágrafos; o que ainda for maior que `chunk_size` é separado por frases; o que
   ainda for maior é cortado por caracteres.
3. Agrupa as partes em chunks de até `chunk_size` caracteres.
4. Cada novo chunk começa com os últimos `overlap` caracteres do anterior — assim uma ideia que cruza a
   fronteira aparece inteira em pelo menos um chunk.

Medimos em caracteres (não tokens) por simplicidade e independência do tokenizer; ~800 caracteres ≈
200 tokens em português.
"""

from __future__ import annotations

import io
import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def extract_text(kind: str, data: bytes) -> str:
    if kind == "txt":
        return data.decode("utf-8")
    if kind == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n\n".join(pages)
    raise ValueError(f"Tipo não suportado: {kind}")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_units(text: str, size: int) -> list[str]:
    units: list[str] = []
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        for sentence in (s.strip() for s in _SENTENCE_SPLIT.split(paragraph)):
            if not sentence:
                continue
            if len(sentence) <= size:
                units.append(sentence)
            else:
                units.extend(sentence[i : i + size] for i in range(0, len(sentence), size))
    return units


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser positivo.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap deve estar em [0, chunk_size).")
    text = normalize(text)
    if not text:
        return []
    chunks: list[str] = []
    current = ""
    for unit in _split_units(text, chunk_size - overlap if overlap else chunk_size):
        candidate = f"{current}\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        # Começa o overlap numa fronteira de palavra para não cortar palavras ao meio.
        if tail and " " in tail:
            tail = tail[tail.index(" ") + 1 :]
        current = f"{tail} {unit}".strip() if tail else unit
    if current:
        chunks.append(current)
    return chunks
