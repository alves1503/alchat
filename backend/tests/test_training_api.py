"""Fluxos 8–11: importar dataset, validar, criar experimento de treino e registrar avaliação."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import ADMIN

VALID = {"messages": [{"role": "user", "content": "O que é LoRA?"}, {"role": "assistant", "content": "Uma técnica de ajuste eficiente."}]}
INVALID = {"messages": [{"role": "user", "content": "pergunta sem resposta"}]}


def _create_dataset(client, name="demo"):
    r = client.post("/api/v1/datasets", json={"name": name, "source": "testes"}, headers=ADMIN)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _import(client, ds_id, records, filename="d.jsonl"):
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in records).encode()
    return client.post(f"/api/v1/datasets/{ds_id}/import", files={"file": (filename, content, "application/json")}, headers=ADMIN)


def test_dataset_requires_admin(client):
    assert client.post("/api/v1/datasets", json={"name": "x"}).status_code == 401


def test_dataset_import_validate_fix_and_version(client, settings):
    ds = _create_dataset(client)
    r = _import(client, ds, [VALID, VALID, INVALID, {"foo": 1}])
    assert r.status_code == 200
    assert r.json() | {"errors": None} == {"imported": 4, "valid": 2, "invalid": 2, "errors": None}

    # Versionar com inválidos é bloqueado.
    assert client.post(f"/api/v1/datasets/{ds}/versions", json={}, headers=ADMIN).status_code == 422

    invalid = client.get(f"/api/v1/datasets/{ds}/records", params={"only_invalid": True}).json()
    assert invalid["total"] == 2
    first, second = invalid["items"]
    fixed = client.put(f"/api/v1/datasets/{ds}/records/{first['id']}", json=VALID, headers=ADMIN).json()
    assert fixed["is_valid"] is True
    assert client.delete(f"/api/v1/datasets/{ds}/records/{second['id']}", headers=ADMIN).status_code == 204

    v = client.post(f"/api/v1/datasets/{ds}/versions", json={"validation_ratio": 0.34, "seed": 7}, headers=ADMIN)
    assert v.status_code == 201, v.text
    version = v.json()
    assert version["version"] == 1 and version["record_count"] == 3
    assert version["train_count"] == 2 and version["val_count"] == 1
    assert len(version["checksum"]) == 64
    train_file = settings.datasets_dir / ds / "v1" / "train.jsonl"
    assert train_file.exists() and len(train_file.read_text(encoding="utf-8").splitlines()) == 2

    detail = client.get(f"/api/v1/datasets/{ds}").json()
    assert detail["stats"] == {"records": 3, "valid": 3, "invalid": 0}
    assert len(detail["versions"]) == 1


def test_import_rejects_bad_files(client):
    ds = _create_dataset(client, "bad")
    r = client.post(f"/api/v1/datasets/{ds}/import", files={"file": ("x.csv", b"a,b", "text/csv")}, headers=ADMIN)
    assert r.status_code == 422
    r = client.post(f"/api/v1/datasets/{ds}/import", files={"file": ("x.jsonl", b"{nao json", "application/json")}, headers=ADMIN)
    assert r.status_code == 422


def _version(client, n=4):
    ds = _create_dataset(client, f"ds-{n}")
    _import(client, ds, [VALID] * n)
    return client.post(f"/api/v1/datasets/{ds}/versions", json={"validation_ratio": 0.25}, headers=ADMIN).json()["id"]


def test_training_job_lifecycle(client, state):
    from rq import Queue

    vid = _version(client)
    body = {"name": "exp-1", "dataset_version_id": vid, "hyperparameters": {"lora_r": 4, "epochs": 1, "max_steps": 2}}
    r = client.post("/api/v1/training/jobs", json=body, headers=ADMIN)
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["status"] == "queued"
    assert job["hyperparameters"]["lora_r"] == 4
    assert job["hyperparameters"]["base_model"] == "Qwen/Qwen3-0.6B"
    assert Queue("training", connection=state.redis).count == 1  # enfileirado para o worker

    # Apenas um treino ativo por vez (limite de RAM).
    assert client.post("/api/v1/training/jobs", json=body, headers=ADMIN).status_code == 409

    detail = client.get(f"/api/v1/training/jobs/{job['id']}").json()
    assert detail["metrics"] == [] and detail["eta_seconds"] is None  # sem progresso, sem ETA inventado

    assert client.post(f"/api/v1/training/jobs/{job['id']}/cancel", headers=ADMIN).json()["status"] == "cancelled"

    experiments = client.get("/api/v1/experiments").json()
    assert experiments[0]["id"] == job["id"] and experiments[0]["dataset_version"] == 1


def test_training_rejects_invalid_hyperparameters(client):
    vid = _version(client, 3)
    for hp in ({"learning_rate": 5}, {"nao_existe": 1}, {"lora_dropout": 1.5}):
        r = client.post("/api/v1/training/jobs", json={"name": "x", "dataset_version_id": vid, "hyperparameters": hp}, headers=ADMIN)
        assert r.status_code == 422, hp


def test_hyperparameter_docs_cover_defaults(client):
    data = client.get("/api/v1/training/hyperparameters").json()
    documented = set(data["docs"])
    for key in ("learning_rate", "batch_size", "gradient_accumulation_steps", "epochs", "max_seq_length",
                "lora_r", "lora_alpha", "lora_dropout", "weight_decay", "warmup_ratio", "seed"):
        assert key in documented and key in data["defaults"]


def test_evaluation_creation_and_human_score(client, state):
    from app.infrastructure.database.models import EvaluationResult
    from app.infrastructure.database.session import session_scope

    assert "default" in client.get("/api/v1/evaluations/prompt-sets").json()
    r = client.post("/api/v1/evaluations", json={"name": "baseline", "prompt_set": "default"}, headers=ADMIN)
    assert r.status_code == 201, r.text
    ev = r.json()
    assert ev["status"] == "queued" and ev["adapter_model_id"] is None

    with session_scope() as s:
        res = EvaluationResult(evaluation_id=ev["id"], prompt_id="p1", variant="base", prompt="?", output="!", checks={})
        s.add(res)
        s.flush()
        rid = res.id
    r = client.patch(f"/api/v1/evaluations/{ev['id']}/results/{rid}", json={"human_score": 4}, headers=ADMIN)
    assert r.json()["human_score"] == 4
    assert client.patch(f"/api/v1/evaluations/{ev['id']}/results/{rid}", json={"human_score": 9}, headers=ADMIN).status_code == 422


def test_evaluation_rejects_path_traversal(client):
    r = client.post("/api/v1/evaluations", json={"name": "x", "prompt_set": "../../etc/passwd"}, headers=ADMIN)
    assert r.status_code == 422


def test_adapter_scan_registers_cloud_trained_adapter(client, settings):
    adapter = settings.adapters_dir / "cloud-run-1"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-0.6B", "r": 8, "lora_alpha": 16}))
    r = client.post("/api/v1/models/adapters/scan", headers=ADMIN)
    assert r.status_code == 200
    assert r.json()[0]["kind"] == "adapter" and r.json()[0]["path"] == str(Path(adapter))
    # idempotente
    assert len(client.post("/api/v1/models/adapters/scan", headers=ADMIN).json()) == 1
    assert sum(m["kind"] == "adapter" for m in client.get("/api/v1/models").json()["models"]) == 1
