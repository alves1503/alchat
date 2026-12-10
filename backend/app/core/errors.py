"""Exceções de domínio e seu mapeamento para respostas HTTP.

Os serviços lançam estas exceções (sem conhecer HTTP); `register_exception_handlers`
as converte em JSON com status adequado. Erros inesperados viram 500 sem vazar detalhes internos.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

log = get_logger(__name__)


class AppError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, *, details: object | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class ValidationFailed(AppError):
    status_code = 422
    code = "validation_failed"


class ModelNotLoadedError(AppError):
    status_code = 409
    code = "model_not_loaded"


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"


class BusyError(AppError):
    status_code = 429
    code = "busy"


class InsufficientResourcesError(AppError):
    status_code = 507
    code = "insufficient_resources"


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}},
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", extra={"fields": {"path": request.url.path}})
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Erro interno. Consulte os logs do backend."}},
        )
