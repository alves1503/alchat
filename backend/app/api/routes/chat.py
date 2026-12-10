"""POST /chat/completions — streaming via Server-Sent Events (Aula 25, ADR-004).

Ponte thread → asyncio:
- A geração é síncrona (PyTorch/httpx bloqueantes) e roda numa thread do executor.
- Cada evento é colocado numa `asyncio.Queue` com `loop.call_soon_threadsafe` (única forma segura de
  tocar o event loop a partir de outra thread).
- O gerador assíncrono lê a fila e escreve no formato SSE:  `event: <tipo>\\ndata: <json>\\n\\n`.
- Se o cliente desconectar, o Starlette cancela o gerador; o `finally` sinaliza `cancel_event`, a
  thread para no próximo token e o serviço grava a resposta parcial como `interrupted`.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.deps import AppState, get_state
from app.api.schemas.chat import ChatCompletionIn, ChatCompletionOut
from app.core.rate_limit import rate_limiter
from app.domain.entities import GenerationParams, StreamEvent
from app.infrastructure.database.session import get_db
from app.services.chat.service import ChatRequest

router = APIRouter(prefix="/chat", tags=["chat"])
_chat_limit = rate_limiter("chat", lambda s: s.rate_limit_chat_per_minute)


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/completions",
    response_model=ChatCompletionOut,
    dependencies=[Depends(_chat_limit)],
    responses={200: {"content": {"text/event-stream": {}}, "description": "JSON ou stream SSE (stream=true)."}},
)
async def chat_completions(body: ChatCompletionIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)):
    req = ChatRequest(
        content=body.content,
        params=GenerationParams(**body.params.model_dump()),
        conversation_id=body.conversation_id,
        system_prompt=body.system_prompt,
        use_rag=body.use_rag,
        rag_top_k=body.rag_top_k,
        rag_score_threshold=body.rag_score_threshold,
    )
    # prepare() faz I/O bloqueante (MySQL, embeddings): roda fora do event loop.
    prepared = await run_in_threadpool(state.chat.prepare, db, req)
    db.commit()
    cancel_event = threading.Event()

    if not body.stream:
        chunks: list[str] = []
        thinking: list[str] = []

        def collect(ev: StreamEvent) -> None:
            if ev.kind == "token":
                chunks.append(ev.text)
            elif ev.kind == "thinking":
                thinking.append(ev.text)

        summary = await run_in_threadpool(state.chat.generate, prepared, cancel_event, collect)
        return ChatCompletionOut(
            conversation_id=prepared.conversation_id,
            message_id=prepared.assistant_message_id,
            content="".join(chunks),
            thinking="".join(thinking) or None,
            status=summary["status"],
            usage=summary["usage"],
            latency_ms=summary["latency_ms"],
            ttft_ms=summary["ttft_ms"],
            tokens_per_second=summary["tokens_per_second"],
            sources=prepared.sources_payload(),
        )

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    def emit(ev: StreamEvent) -> None:
        if ev.kind in ("token", "thinking"):
            loop.call_soon_threadsafe(queue.put_nowait, (ev.kind, {"text": ev.text}))

    def worker() -> None:
        try:
            summary = state.chat.generate(prepared, cancel_event, emit)
            kind = "error" if summary["status"] == "error" else "done"
            payload = {"message": summary["error"]} if kind == "error" else summary
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def event_stream():
        yield sse("meta", {
            "conversation_id": prepared.conversation_id,
            "conversation_title": prepared.conversation_title,
            "user_message_id": prepared.user_message_id,
            "assistant_message_id": prepared.assistant_message_id,
            "model_key": prepared.model_key,
            "prompt_tokens": prepared.prompt_tokens,
            "sources": prepared.sources_payload(),
        })
        future = loop.run_in_executor(None, worker)
        try:
            while (item := await queue.get()) is not None:
                yield sse(*item)
        finally:
            cancel_event.set()  # no-op se já terminou; interrompe a geração se o cliente saiu
            await asyncio.shield(future)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # nginx: não bufferizar
    )
