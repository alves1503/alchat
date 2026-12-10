from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import AppState, get_state
from app.api.schemas.common import Message
from app.api.schemas.models import LoadModelIn, ModelsOut, ModelStatusOut, RegisteredModelOut
from app.core.security import require_admin
from app.infrastructure.database.session import get_db

router = APIRouter(prefix="/models", tags=["models"])


def _status(state: AppState) -> ModelStatusOut:
    return ModelStatusOut(**state.manager.status(), default_provider=state.settings.inference_provider)


@router.get("", response_model=ModelsOut)
def list_models(state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    st = _status(state)
    models = [
        RegisteredModelOut.model_validate(m).model_copy(update={"is_active": m.key == st.model_key})
        for m in state.models.list(db)
    ]
    return ModelsOut(models=models, status=st)


@router.get("/status", response_model=ModelStatusOut)
def model_status(state: AppState = Depends(get_state)):
    return _status(state)


@router.post("/load", response_model=ModelStatusOut, status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(require_admin)])
def load_model(body: LoadModelIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    """Inicia o carregamento em segundo plano. Acompanhe por `GET /models/status`."""
    state.models.load(db, body.key)
    return _status(state)


@router.post("/unload", response_model=ModelStatusOut, dependencies=[Depends(require_admin)])
def unload_model(state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    state.models.unload(db)
    return _status(state)


@router.post("/adapters/scan", response_model=list[RegisteredModelOut], dependencies=[Depends(require_admin)])
def scan_adapters(state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    """Registra adaptadores copiados para `training/adapters/` (ex.: treinados numa GPU na nuvem)."""
    return state.models.scan_adapters(db)


@router.get("/ollama/version", response_model=Message)
def ollama_version(state: AppState = Depends(get_state)):
    version = state.ollama.version() if state.ollama else None
    return Message(message=version or "indisponível")
