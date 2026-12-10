from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import AppState, get_state
from app.api.schemas.common import Page
from app.api.schemas.datasets import (
    DatasetCreateIn,
    DatasetOut,
    DatasetVersionOut,
    ImportResultOut,
    RecordIn,
    RecordOut,
    VersionCreateIn,
)
from app.core.rate_limit import rate_limiter
from app.core.security import require_admin
from app.infrastructure.database.models import Dataset
from app.infrastructure.database.session import get_db
from app.infrastructure.storage.files import read_limited, sanitize_filename
from app.repositories.base import get_or_404

router = APIRouter(prefix="/datasets", tags=["datasets"])
_upload_limit = rate_limiter("upload", lambda s: s.rate_limit_upload_per_minute)


def _out(state: AppState, db: Session, ds: Dataset) -> DatasetOut:
    out = DatasetOut.model_validate(ds)
    return out.model_copy(update={
        "stats": state.datasets.stats(db, ds.id),
        "versions": [DatasetVersionOut.model_validate(v) for v in ds.versions],
    })


@router.get("", response_model=list[DatasetOut])
def list_datasets(state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return [_out(state, db, ds) for ds in db.scalars(select(Dataset).order_by(Dataset.created_at.desc()))]


@router.post("", response_model=DatasetOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def create_dataset(body: DatasetCreateIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    ds = state.datasets.create(db, body.name.strip(), body.description, body.source, body.license)
    return _out(state, db, ds)


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return _out(state, db, get_or_404(db, Dataset, dataset_id, "Dataset"))


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_admin)])
def delete_dataset(dataset_id: str, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    state.datasets.delete(db, dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{dataset_id}/import",
    response_model=ImportResultOut,
    dependencies=[Depends(require_admin), Depends(_upload_limit)],
)
def import_dataset(dataset_id: str, file: UploadFile = File(...), state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    """Importa JSON (lista de exemplos) ou JSONL (um exemplo por linha). Exemplos inválidos são importados
    marcados como inválidos, com os erros, para correção na interface."""
    name = sanitize_filename(file.filename, "dataset.jsonl")
    if not name.lower().endswith((".json", ".jsonl")):
        from app.core.errors import ValidationFailed

        raise ValidationFailed("Envie um arquivo .json ou .jsonl.")
    data = read_limited(file.file, state.settings.max_upload_mb * 1024 * 1024)
    return state.datasets.import_file(db, dataset_id, name, data)


@router.get("/{dataset_id}/records", response_model=Page[RecordOut])
def list_records(
    dataset_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    only_invalid: bool = False,
    state: AppState = Depends(get_state),
    db: Session = Depends(get_db),
):
    items, total = state.datasets.list_records(db, dataset_id, page, page_size, only_invalid)
    return Page(items=[RecordOut.model_validate(r) for r in items], total=total, page=page, page_size=page_size)


@router.post("/{dataset_id}/records", response_model=RecordOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def add_record(dataset_id: str, body: RecordIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return state.datasets.upsert_record(db, dataset_id, [m.model_dump() for m in body.messages])


@router.put("/{dataset_id}/records/{record_id}", response_model=RecordOut, dependencies=[Depends(require_admin)])
def update_record(dataset_id: str, record_id: int, body: RecordIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return state.datasets.upsert_record(db, dataset_id, [m.model_dump() for m in body.messages], record_id)


@router.delete("/{dataset_id}/records/{record_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_admin)])
def delete_record(dataset_id: str, record_id: int, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    state.datasets.delete_record(db, dataset_id, record_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{dataset_id}/versions", response_model=DatasetVersionOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def create_version(dataset_id: str, body: VersionCreateIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    return state.datasets.create_version(db, dataset_id, body.validation_ratio, body.seed, body.notes)
