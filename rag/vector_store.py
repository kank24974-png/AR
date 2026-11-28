from __future__ import annotations

from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


class VectorStore:
    def __init__(self, directory: str | Path, collection_name: str, dim: int):
        self.collection_name = collection_name
        Path(directory).mkdir(parents=True, exist_ok=True)
        # path 参数专用于本地文件模式；location 会把 Windows 盘符 C: 解析成 URL 协议
        self.client = QdrantClient(path=str(directory))
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def upsert(self, ids: list[int], vectors: np.ndarray, payloads: list[dict]) -> None:
        self.client.upsert(
            self.collection_name,
            points=[
                models.PointStruct(id=int(i), vector=v.tolist(), payload=p)
                for i, v, p in zip(ids, vectors, payloads)
            ],
        )

    def search(self, vector: np.ndarray, limit: int, score_threshold: float) -> list[models.ScoredPoint]:
        return self.client.query_points(
            self.collection_name,
            query=vector.tolist(),
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        ).points

    def delete(self, ids: list[int]) -> None:
        if ids:
            self.client.delete(self.collection_name, points_selector=ids)

    def close(self) -> None:
        self.client.close()

    def count(self) -> int:
        return int(self.client.count(self.collection_name, exact=True).count)
