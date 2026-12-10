"""Armazenamento vetorial no Qdrant (Aula 28).

Cada chunk vira um "ponto": (id, vetor, payload). A distância é cosseno; como os embeddings já saem
normalizados, cosseno = produto escalar. O payload carrega o texto e a origem, permitindo citar fontes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.domain.entities import RetrievedChunk


class QdrantVectorStore:
    def __init__(self, url: str, collection: str) -> None:
        self._client = QdrantClient(url=url, timeout=30)
        self.collection = collection

    def healthy(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            return False

    def ensure_collection(self, dimension: int) -> None:
        if self._client.collection_exists(self.collection):
            current = self._client.get_collection(self.collection).config.params.vectors
            size = getattr(current, "size", None)
            if size is not None and size != dimension:
                raise ValueError(
                    f"Coleção '{self.collection}' tem dimensão {size}, mas o modelo de embeddings gera {dimension}. "
                    "Ao trocar o modelo de embeddings é preciso reindexar (apague os documentos e envie de novo)."
                )
            return
        self._client.create_collection(
            self.collection, vectors_config=qm.VectorParams(size=dimension, distance=qm.Distance.COSINE)
        )
        self._client.create_payload_index(self.collection, "document_id", qm.PayloadSchemaType.KEYWORD)

    def upsert(self, ids: Sequence[str], vectors: Sequence[Sequence[float]], payloads: Sequence[dict[str, Any]]) -> None:
        points = [qm.PointStruct(id=i, vector=list(v), payload=p) for i, v, p in zip(ids, vectors, payloads, strict=True)]
        for start in range(0, len(points), 128):
            self._client.upsert(self.collection, points=points[start : start + 128], wait=True)

    def search(self, vector: Sequence[float], top_k: int, score_threshold: float) -> list[RetrievedChunk]:
        if not self._client.collection_exists(self.collection):
            return []
        response = self._client.query_points(
            self.collection, query=list(vector), limit=top_k, score_threshold=score_threshold, with_payload=True
        )
        return [
            RetrievedChunk(
                document_id=str(p.payload.get("document_id")),
                filename=str(p.payload.get("filename")),
                chunk_index=int(p.payload.get("chunk_index", 0)),
                text=str(p.payload.get("text", "")),
                score=float(p.score),
            )
            for p in response.points
            if p.payload
        ]

    def delete_document(self, document_id: str) -> None:
        if not self._client.collection_exists(self.collection):
            return
        self._client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))])
            ),
            wait=True,
        )

    def count(self) -> int | None:
        try:
            if not self._client.collection_exists(self.collection):
                return 0
            return self._client.count(self.collection, exact=True).count
        except Exception:  # noqa: BLE001
            return None
