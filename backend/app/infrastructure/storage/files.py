"""Armazenamento de arquivos em disco com validação.

Proteções:
- Limite de tamanho lido em blocos (não carrega uploads gigantes na memória antes de rejeitar).
- Nome de arquivo nunca é usado como caminho: salvamos por hash/UUID e guardamos o nome original só como
  metadado — elimina path traversal ("../../etc/passwd").
- Validação de tipo pelo conteúdo (assinatura %PDF, UTF-8 decodificável), não apenas pela extensão.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import BinaryIO

from app.core.errors import ValidationFailed

_CHUNK = 1024 * 1024
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")


def sanitize_filename(name: str | None, default: str = "arquivo") -> str:
    base = Path(name or default).name  # remove qualquer diretório
    cleaned = _SAFE_NAME.sub("_", base).strip(" .")
    return (cleaned or default)[:200]


def read_limited(stream: BinaryIO, max_bytes: int) -> bytes:
    buf = bytearray()
    while chunk := stream.read(_CHUNK):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ValidationFailed(f"Arquivo excede o limite de {max_bytes // (1024 * 1024)} MB.")
    return bytes(buf)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_document_type(filename: str, data: bytes) -> str:
    """Retorna 'pdf' ou 'txt' após checar o conteúdo; lança ValidationFailed caso contrário."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise ValidationFailed("O arquivo tem extensão .pdf mas não é um PDF válido.")
        return "pdf"
    if suffix in {".txt", ".md"}:
        if b"\x00" in data[:4096]:
            raise ValidationFailed("Arquivo de texto contém bytes binários.")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationFailed("Arquivo de texto deve estar em UTF-8.") from exc
        return "txt"
    raise ValidationFailed("Tipo de arquivo não suportado. Envie PDF, TXT ou MD.")


def write_bytes(directory: Path, name: str, data: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(data)
    return path
