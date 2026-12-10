"""RAG (upload → ingestão → busca → contexto no chat) e validações de segurança de upload."""

from __future__ import annotations

from conftest import ADMIN

DOC = (
    "O Qdrant é um banco de dados vetorial escrito em Rust.\n\n"
    "Ele armazena embeddings e permite busca por similaridade de cosseno.\n\n"
    "O Redis é usado no ALCHAT para filas de processamento com RQ."
).encode()


def _upload(client, name="kb.txt", data=DOC):
    return client.post("/api/v1/rag/documents", files={"file": (name, data, "text/plain")},
                       data={"chunk_size": "200", "chunk_overlap": "20"}, headers=ADMIN)


def test_rag_upload_ingest_search_and_chat(client, state, loaded, provider):
    r = _upload(client)
    assert r.status_code == 202, r.text
    doc = r.json()
    assert doc["status"] == "queued"

    # O worker real processa via fila; aqui executamos a mesma função de ingestão diretamente.
    from app.infrastructure.database.session import session_scope

    with session_scope() as s:
        result = state.rag.ingest(s, doc["id"])
    assert result["chunks"] >= 1
    listed = client.get("/api/v1/rag/documents").json()[0]
    assert listed["status"] == "indexed" and listed["chunk_count"] == result["chunks"]

    hits = client.post("/api/v1/rag/search", json={"query": "banco de dados vetorial Qdrant", "score_threshold": 0.1}).json()
    assert hits and "Qdrant" in hits[0]["text"]

    r = client.post("/api/v1/chat/completions", json={
        "content": "O que é o Qdrant?", "stream": False, "use_rag": True, "rag_score_threshold": 0.1})
    body = r.json()
    assert body["sources"] and body["sources"][0]["filename"] == "kb.txt"
    assert "Qdrant" in provider.last_messages[0].content  # trecho injetado no system prompt

    assert client.delete(f"/api/v1/rag/documents/{doc['id']}", headers=ADMIN).status_code == 204
    assert state.vector_store.count() == 0


def test_document_deleted_during_ingestion_leaves_no_vectors(client, state):
    doc = _upload(client).json()
    embeddings = state.rag._embeddings
    original = embeddings.embed

    def embed_then_delete(texts):  # simula o usuário apagando o documento no meio da ingestão
        vectors = original(texts)
        assert client.delete(f"/api/v1/rag/documents/{doc['id']}", headers=ADMIN).status_code == 204
        return vectors

    embeddings.embed = embed_then_delete
    try:
        from app.infrastructure.database.session import session_scope

        with session_scope() as s:
            result = state.rag.ingest(s, doc["id"])
    finally:
        embeddings.embed = original
    assert result["deleted"] is True
    assert state.vector_store.count() == 0


def test_rag_rejects_duplicates_and_fake_pdf(client):
    assert _upload(client).status_code == 202
    assert _upload(client).status_code == 409
    assert _upload(client, "fake.pdf", b"isto nao e pdf").status_code == 422
    assert _upload(client, "script.exe", b"MZ...").status_code == 422


def test_upload_size_limit(client, state):
    state.settings.max_upload_mb = 1
    big = b"a" * (1024 * 1024 + 10)
    assert _upload(client, "big.txt", big).status_code == 422


def test_filename_is_sanitized(client):
    r = _upload(client, "../../etc/passwd.txt", b"conteudo seguro aqui")
    assert r.status_code == 202
    assert "/" not in r.json()["filename"] and ".." not in r.json()["filename"].split("passwd")[0].strip("_")


def test_rate_limit(client, state, loaded):
    state.settings.rate_limit_chat_per_minute = 2
    codes = [client.post("/api/v1/chat/completions", json={"content": "x", "stream": False}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_errors_do_not_leak_internals(client):
    r = client.get("/api/v1/conversations/nao-existe")
    assert r.status_code == 404 and set(r.json()["error"]) == {"code", "message", "details"}


def test_placeholder_admin_key_is_rejected_outside_tests(monkeypatch):
    """Uma chave de exemplo pública não pode liberar os endpoints administrativos."""
    from fastapi import HTTPException

    from app.core import security
    from app.core.config import Settings

    for placeholder in ("change-me", "troque-esta-chave"):
        fake = Settings(admin_api_key=placeholder, environment="development")
        monkeypatch.setattr(security, "get_settings", lambda fake=fake: fake)
        try:
            security.require_admin(x_api_key=placeholder)
        except HTTPException as exc:
            assert exc.status_code == 503
        else:
            raise AssertionError("placeholder aceito")
