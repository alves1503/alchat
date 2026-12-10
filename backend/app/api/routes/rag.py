from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.deps import AppState, get_state
from app.api.schemas.rag import RagDocumentOut, RagSearchIn, RetrievedChunkOut
from app.core.rate_limit import rate_limiter
from app.core.security import require_admin
from app.infrastructure.database.models import RagDocument
from app.infrastructure.database.session import get_db
from app.infrastructure.redis.client import QUEUE_INGESTION, commit_and_enqueue
from app.infrastructure.storage.files import read_limited

router = APIRouter(prefix="/rag", tags=["rag"])
_upload_limit = rate_limiter("upload", lambda s: s.rate_limit_upload_per_minute)


@router.get("/documents", response_model=list[RagDocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return list(db.scalars(select(RagDocument).order_by(RagDocument.created_at.desc())))


@router.post(
    "/documents",
    response_model=RagDocumentOut,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_admin), Depends(_upload_limit)],
)
def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(800),
    chunk_overlap: int = Form(120),
    state: AppState = Depends(get_state),
    db: Session = Depends(get_db),
):
    """Salva o arquivo e enfileira a ingestão (extração → chunks → embeddings → Qdrant) no worker."""
    data = read_limited(file.file, state.settings.max_upload_mb * 1024 * 1024)
    try:
        doc = state.rag.register_upload(db, file.filename or "documento.txt", data, chunk_size, chunk_overlap)
    except ValueError as exc:
        from app.core.errors import ValidationFailed

        raise ValidationFailed(str(exc)) from exc
    if state.redis is not None:  # commit antes de enfileirar (ADR-009)
        commit_and_enqueue(db, state.redis, QUEUE_INGESTION, "app.workers.tasks.run_ingestion_job", doc, "ingestion")
    else:
        db.commit()
    return doc


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_admin)])
def delete_document(document_id: str, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    state.rag.delete(db, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/search", response_model=list[RetrievedChunkOut])
async def search(body: RagSearchIn, state: AppState = Depends(get_state)):
    """Busca semântica isolada — útil para depurar o retrieval antes de usá-lo no chat."""
    return await run_in_threadpool(state.rag.search, body.query, body.top_k, body.score_threshold)
