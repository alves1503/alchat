"""Fluxos 4–7: enviar mensagem, receber resposta (stream e não-stream), persistir e recuperar histórico."""

from __future__ import annotations

import threading

from conftest import parse_sse


def test_health_live(client):
    assert client.get("/api/v1/system/health/live").json() == {"status": "ok"}


def test_chat_without_model_returns_409(client):
    r = client.post("/api/v1/chat/completions", json={"content": "oi", "stream": False})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "model_not_loaded"


def test_chat_stream_persists_conversation(client, loaded):
    r = client.post("/api/v1/chat/completions", json={"content": "Olá mundo", "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done"
    text = "".join(d["text"] for k, d in events if k == "token")
    assert "Olá mundo" in text
    meta = events[0][1]
    done = events[-1][1]
    assert done["status"] == "complete" and done["usage"]["completion_tokens"] > 0

    conv = client.get(f"/api/v1/conversations/{meta['conversation_id']}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    assert conv["messages"][1]["status"] == "complete"
    assert conv["messages"][1]["content"].strip() == text.strip()
    assert conv["title"] == "Olá mundo"  # título automático a partir da 1ª mensagem

    metrics = client.get("/api/v1/system/metrics").json()
    assert metrics["inference"]["count"] == 1
    assert metrics["counts"]["conversations"] == 1


def test_chat_history_is_sent_to_model(client, loaded, provider):
    first = client.post("/api/v1/chat/completions", json={"content": "primeira pergunta", "stream": False}).json()
    client.post("/api/v1/chat/completions", json={"conversation_id": first["conversation_id"], "content": "segunda", "stream": False})
    roles = [m.role for m in provider.last_messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert provider.last_messages[1].content == "primeira pergunta"


def test_chat_non_stream_and_thinking(client, loaded):
    r = client.post("/api/v1/chat/completions", json={"content": "teste", "stream": False, "params": {"enable_thinking": True}})
    body = r.json()
    assert r.status_code == 200
    assert body["thinking"] == "pensando..."
    assert body["status"] == "complete"


def test_generation_params_validated(client, loaded):
    r = client.post("/api/v1/chat/completions", json={"content": "x", "stream": False, "params": {"max_new_tokens": 5000, "context_window": 4096}})
    assert r.status_code == 422
    r = client.post("/api/v1/chat/completions", json={"content": "x", "stream": False, "params": {"temperature": 5}})
    assert r.status_code == 422  # validação do Pydantic


def test_max_new_tokens_respected(client, loaded):
    r = client.post("/api/v1/chat/completions", json={"content": "a b c d e f g", "stream": False, "params": {"max_new_tokens": 3}})
    assert r.json()["usage"]["completion_tokens"] == 3


def test_cancelled_generation_is_saved_as_interrupted(client, loaded, state):
    from app.domain.entities import GenerationParams
    from app.infrastructure.database.models import Message
    from app.infrastructure.database.session import session_scope
    from app.services.chat.service import ChatRequest

    with session_scope() as s:
        prepared = state.chat.prepare(s, ChatRequest(content="uma resposta longa", params=GenerationParams()))
    cancel = threading.Event()
    received = []

    def emit(ev):
        received.append(ev)
        if len([e for e in received if e.kind == "token"]) == 2:
            cancel.set()  # simula o botão "Parar" após 2 tokens

    summary = state.chat.generate(prepared, cancel, emit)
    assert summary["status"] == "interrupted"
    with session_scope() as s:
        msg = s.get(Message, prepared.assistant_message_id)
        assert msg.status == "interrupted"
        assert len(msg.content.split()) == 2


def test_conversation_crud_and_pagination(client):
    ids = [client.post("/api/v1/conversations", json={"title": f"c{i}"}).json()["id"] for i in range(5)]
    page = client.get("/api/v1/conversations", params={"page": 1, "page_size": 2}).json()
    assert page["total"] == 5 and len(page["items"]) == 2

    r = client.patch(f"/api/v1/conversations/{ids[0]}", json={"title": "Renomeada"})
    assert r.json()["title"] == "Renomeada"
    assert client.get("/api/v1/conversations", params={"q": "Renom"}).json()["total"] == 1

    assert client.delete(f"/api/v1/conversations/{ids[0]}").status_code == 204
    assert client.get(f"/api/v1/conversations/{ids[0]}").status_code == 404


def test_message_cursor_pagination(client, loaded):
    conv = None
    for i in range(3):
        body = {"content": f"m{i}", "stream": False}
        if conv:
            body["conversation_id"] = conv
        conv = client.post("/api/v1/chat/completions", json=body).json()["conversation_id"]
    latest = client.get(f"/api/v1/conversations/{conv}", params={"limit": 2}).json()
    assert latest["has_more"] is True
    assert [m["role"] for m in latest["messages"]] == ["user", "assistant"]
    older = client.get(f"/api/v1/conversations/{conv}", params={"limit": 10, "before_id": latest["messages"][0]["id"]}).json()
    assert len(older["messages"]) == 4 and older["has_more"] is False
    ids = [m["id"] for m in older["messages"] + latest["messages"]]
    assert ids == sorted(ids)  # ordem cronológica


def test_model_load_requires_admin(client):
    assert client.post("/api/v1/models/load", json={"key": "qwen3-0.6b"}).status_code == 401
    assert client.post("/api/v1/models/load", json={"key": "qwen3-0.6b"}, headers={"X-API-Key": "errada"}).status_code == 401


def test_model_load_and_unload(client, state):
    from conftest import ADMIN

    r = client.post("/api/v1/models/load", json={"key": "qwen3-0.6b"}, headers=ADMIN)
    assert r.status_code == 202
    for _ in range(50):
        st = client.get("/api/v1/models/status").json()
        if st["status"] == "loaded":
            break
        threading.Event().wait(0.02)
    assert st["status"] == "loaded" and st["model_key"] == "qwen3-0.6b"
    models = client.get("/api/v1/models").json()["models"]
    assert [m["key"] for m in models if m["is_active"]] == ["qwen3-0.6b"]
    assert client.post("/api/v1/models/unload", headers=ADMIN).json()["status"] == "unloaded"
