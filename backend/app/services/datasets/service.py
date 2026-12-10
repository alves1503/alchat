"""Gerenciamento de datasets (Aula 16).

Modelo mental:
- `dataset_records` é o RASCUNHO editável.
- Criar uma VERSÃO valida tudo, embaralha com semente, divide treino/validação e grava dois JSONL
  imutáveis + SHA-256. Treinos sempre apontam para uma versão — nunca para o rascunho — então editar o
  rascunho depois não altera o que um experimento antigo usou.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alchat_training.data import checksum_records, parse_records, split_train_validation, validate_example, write_jsonl
from app.core.config import Settings
from app.core.errors import ConflictError, ValidationFailed
from app.infrastructure.database.models import Dataset, DatasetRecord, DatasetVersion
from app.repositories.base import audit, get_or_404, paginate

MAX_RECORDS_PER_IMPORT = 50_000


class DatasetService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    # ------------------------------------------------------------------ datasets

    def create(self, session: Session, name: str, description: str | None, source: str, license: str | None) -> Dataset:
        if session.scalar(select(Dataset).where(Dataset.name == name)):
            raise ConflictError(f"Já existe um dataset chamado '{name}'.")
        ds = Dataset(name=name, description=description, source=source, license=license)
        session.add(ds)
        session.flush()
        audit(session, "dataset.create", "dataset", ds.id, name=name)
        return ds

    def stats(self, session: Session, dataset_id: str) -> dict[str, int]:
        total = session.scalar(select(func.count()).where(DatasetRecord.dataset_id == dataset_id)) or 0
        valid = session.scalar(
            select(func.count()).where(DatasetRecord.dataset_id == dataset_id, DatasetRecord.is_valid.is_(True))
        ) or 0
        return {"records": int(total), "valid": int(valid), "invalid": int(total - valid)}

    def delete(self, session: Session, dataset_id: str) -> None:
        ds = get_or_404(session, Dataset, dataset_id, "Dataset")
        audit(session, "dataset.delete", "dataset", ds.id, name=ds.name)
        session.delete(ds)

    # ------------------------------------------------------------------ registros

    def import_file(self, session: Session, dataset_id: str, filename: str, raw: bytes) -> dict[str, Any]:
        ds = get_or_404(session, Dataset, dataset_id, "Dataset")
        try:
            records = parse_records(raw.decode("utf-8-sig"), filename)
        except UnicodeDecodeError as exc:
            raise ValidationFailed("O arquivo deve estar em UTF-8.") from exc
        except ValueError as exc:  # inclui JSONDecodeError
            raise ValidationFailed(f"Não foi possível ler o arquivo: {exc}") from exc
        if len(records) > MAX_RECORDS_PER_IMPORT:
            raise ValidationFailed(f"Máximo de {MAX_RECORDS_PER_IMPORT} exemplos por importação.")
        valid = invalid = 0
        errors_preview: list[dict[str, Any]] = []
        for i, rec in enumerate(records):
            errs = validate_example(rec)
            messages = rec.get("messages") if isinstance(rec, dict) else None
            if not isinstance(messages, list):
                messages = []
            session.add(
                DatasetRecord(
                    dataset_id=ds.id,
                    messages=messages,
                    source=f"import:{filename}",
                    is_valid=not errs,
                    validation_errors=errs,
                )
            )
            if errs:
                invalid += 1
                if len(errors_preview) < 20:
                    errors_preview.append({"index": i, "errors": errs})
            else:
                valid += 1
        session.flush()
        audit(session, "dataset.import", "dataset", ds.id, filename=filename, valid=valid, invalid=invalid)
        return {"imported": valid + invalid, "valid": valid, "invalid": invalid, "errors": errors_preview}

    def list_records(self, session: Session, dataset_id: str, page: int, page_size: int, only_invalid: bool) -> tuple[list[DatasetRecord], int]:
        get_or_404(session, Dataset, dataset_id, "Dataset")
        stmt = select(DatasetRecord).where(DatasetRecord.dataset_id == dataset_id)
        if only_invalid:
            stmt = stmt.where(DatasetRecord.is_valid.is_(False))
        return paginate(session, stmt.order_by(DatasetRecord.id), page, page_size)

    def upsert_record(self, session: Session, dataset_id: str, messages: list[dict[str, Any]], record_id: int | None = None) -> DatasetRecord:
        get_or_404(session, Dataset, dataset_id, "Dataset")
        errs = validate_example({"messages": messages})
        if record_id is None:
            rec = DatasetRecord(dataset_id=dataset_id, messages=messages, source="manual")
            session.add(rec)
        else:
            rec = get_or_404(session, DatasetRecord, record_id, "Registro")
            if rec.dataset_id != dataset_id:
                raise ValidationFailed("O registro não pertence a este dataset.")
            rec.messages = messages
        rec.is_valid, rec.validation_errors = not errs, errs
        session.flush()
        return rec

    def delete_record(self, session: Session, dataset_id: str, record_id: int) -> None:
        rec = get_or_404(session, DatasetRecord, record_id, "Registro")
        if rec.dataset_id != dataset_id:
            raise ValidationFailed("O registro não pertence a este dataset.")
        session.delete(rec)

    # ------------------------------------------------------------------ versões

    def create_version(self, session: Session, dataset_id: str, validation_ratio: float, seed: int, notes: str | None) -> DatasetVersion:
        ds = get_or_404(session, Dataset, dataset_id, "Dataset")
        if not 0 <= validation_ratio <= 0.5:
            raise ValidationFailed("validation_ratio deve estar entre 0 e 0.5.")
        rows = list(session.scalars(select(DatasetRecord).where(DatasetRecord.dataset_id == ds.id).order_by(DatasetRecord.id)))
        # Revalida no momento do congelamento: as regras podem ter mudado desde a importação.
        records, invalid = [], 0
        for row in rows:
            example = {"messages": row.messages}
            if validate_example(example):
                invalid += 1
            else:
                records.append(example)
        if invalid:
            raise ValidationFailed(f"Há {invalid} exemplo(s) inválido(s). Corrija ou remova antes de versionar.")
        if len(records) < 2:
            raise ValidationFailed("São necessários ao menos 2 exemplos válidos para criar uma versão.")
        train, val = split_train_validation(records, validation_ratio, seed)
        version = (session.scalar(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == ds.id)) or 0) + 1
        base = self._settings.datasets_dir / ds.id / f"v{version}"
        write_jsonl(base / "train.jsonl", train)
        write_jsonl(base / "validation.jsonl", val)
        dv = DatasetVersion(
            dataset_id=ds.id,
            version=version,
            record_count=len(records),
            train_count=len(train),
            val_count=len(val),
            validation_ratio=validation_ratio,
            seed=seed,
            checksum=checksum_records(train + val),
            train_path=str(base / "train.jsonl"),
            val_path=str(base / "validation.jsonl"),
            notes=notes,
        )
        session.add(dv)
        session.flush()
        audit(session, "dataset.version", "dataset", ds.id, version=version, checksum=dv.checksum)
        return dv
