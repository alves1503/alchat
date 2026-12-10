"""Serviço de RAG: upload → ingestão (worker) → busca semântica (API).

RAG ≠ fine-tuning (Aula 29):
- RAG injeta conhecimento no PROMPT, em tempo de inferência. Os pesos do modelo não mudam. Atualizar o
  conhecimento = trocar documentos. Ótimo para fatos que mudam e para citar fontes.
- Fine-tuning altera os PESOS (ou adiciona um adaptador). Ensina estilo, formato e comportamento; é ruim
  para memorizar fatos precisos e caro de atualizar.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ConflictError
from app.core.logging import get_logger
from app.domain.entities import RetrievedChunk
from app.domain.interfaces import EmbeddingProvider, VectorStore
from app.infrastructure.database.models import RagDocument
from app.infrastructure.storage.files import detect_document_type, sanitize_filename, sha256_bytes, write_bytes
from app.repositories.base import audit, get_or_404
from app.services.rag.chunking import chunk_text, extract_text

log = get_logger(__name__)


class RagService:
    def __init__(self, settings: Settings, embeddings: EmbeddingProvider, store: VectorStore) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._store = store

    # ------------------------------------------------------------------ API

    def register_upload(self, session: Session, filename: str, data: bytes, chunk_size: int, chunk_overlap: int) -> RagDocument:
        if not 100 <= chunk_size <= 4000:
            raise ValueError("chunk_size deve estar entre 100 e 4000 caracteres.")
        if not 0 <= chunk_overlap < chunk_size // 2:
            raise ValueError("chunk_overlap deve estar entre 0 e metade do chunk_size.")
        safe_name = sanitize_filename(filename)
        kind = detect_document_type(safe_name, data)
        digest = sha256_bytes(data)
        if session.scalar(select(RagDocument).where(RagDocument.sha256 == digest)):
            raise ConflictError("Este documento já foi enviado (mesmo conteúdo SHA-256).")
        path = write_bytes(self._settings.uploads_dir / "rag", f"{digest}.{kind}", data)
        doc = RagDocument(
            filename=safe_name,
            content_type=kind,
            size_bytes=len(data),
            sha256=digest,
            storage_path=str(path),
            status="queued",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=self._embeddings.model_name,
        )
        session.add(doc)
        session.flush()
        audit(session, "rag.upload", "rag_document", doc.id, filename=safe_name, size=len(data))
        return doc

    def search(self, query: str, top_k: int, score_threshold: float) -> list[RetrievedChunk]:
        vector = self._embeddings.embed([query])[0]
        return self._store.search(vector, top_k=top_k, score_threshold=score_threshold)

    def delete(self, session: Session, document_id: str) -> None:
        doc = get_or_404(session, RagDocument, document_id, "Documento")
        self._store.delete_document(doc.id)
        try:
            from pathlib import Path

            Path(doc.storage_path).unlink(missing_ok=True)
        except OSError:
            log.warning("rag_file_delete_failed", extra={"fields": {"id": doc.id}})
        audit(session, "rag.delete", "rag_document", doc.id, filename=doc.filename)
        session.delete(doc)

    # ------------------------------------------------------------------ worker

    def ingest(self, session: Session, document_id: str) -> dict[str, Any]:
        doc = get_or_404(session, RagDocument, document_id, "Documento")
        doc.status = "processing"
        session.commit()
        try:
            from pathlib import Path

            data = Path(doc.storage_path).read_bytes()
            text = extract_text(doc.content_type, data)
            chunks = chunk_text(text, doc.chunk_size, doc.chunk_overlap)
            if not chunks:
                raise ValueError("Nenhum texto extraível (PDF escaneado sem OCR?).")
            vectors = self._embeddings.embed(chunks)
            self._store.ensure_collection(len(vectors[0]))
            self._store.delete_document(doc.id)  # reprocessamento idempotente
            ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.id}:{i}")) for i in range(len(chunks))]
            payloads = [
                {"document_id": doc.id, "filename": doc.filename, "chunk_index": i, "text": c}
                for i, c in enumerate(chunks)
            ]
            self._store.upsert(ids, vectors, payloads)
            doc.status, doc.chunk_count, doc.char_count, doc.error = "indexed", len(chunks), len(text), None
            session.commit()
            return {"chunks": len(chunks), "chars": len(text)}
        except Exception as exc:
            session.rollback()
            doc = session.get(RagDocument, document_id)
            if doc is None:
                # O documento foi apagado enquanto era processado: a exclusão já removeu os pontos que
                # existiam, mas o upsert acima pode ter gravado novos. Remove-os para não deixar órfãos.
                self._store.delete_document(document_id)
                log.info("rag_deleted_during_ingestion", extra={"fields": {"id": document_id}})
                return {"chunks": 0, "chars": 0, "deleted": True}
            doc.status, doc.error = "failed", f"{type(exc).__name__}: {exc}"
            session.commit()
            raise
