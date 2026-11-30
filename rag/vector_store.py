from __future__ import annotations

from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

Hit = tuple[str, models.ScoredPoint]


class VectorStore:
    """文本块与图片向量分别存于两个集合，维度相同，检索时合并排序。"""

    def __init__(self, directory: str | Path, collection_name: str | None = None, dim: int | None = None):
        """不传 collection_name 时只用于按 doc_id 删除，不会创建集合，也不需要加载嵌入模型。"""
        self.collection_name = collection_name
        self.image_collection = f"{collection_name}_images" if collection_name else None
        Path(directory).mkdir(parents=True, exist_ok=True)
        # path 参数专用于本地文件模式；location 会把 Windows 盘符 C: 解析成 URL 协议
        self.client = QdrantClient(path=str(directory))
        if collection_name is not None:
            for name in (self.collection_name, self.image_collection):
                if not self.client.collection_exists(name):
                    self.client.create_collection(
                        name,
                        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                    )

    def upsert(self, ids: list[int], vectors: np.ndarray, payloads: list[dict]) -> None:
        self._upsert(self.collection_name, ids, vectors, payloads)

    def upsert_images(self, ids: list[int], vectors: np.ndarray, payloads: list[dict]) -> None:
        self._upsert(self.image_collection, ids, vectors, payloads)

    def search(self, vector: np.ndarray, limit: int, score_threshold: float) -> list[Hit]:
        hits: list[Hit] = []
        for kind, name in (("text", self.collection_name), ("image", self.image_collection)):
            points = self.client.query_points(
                name, query=vector.tolist(), limit=limit, score_threshold=score_threshold, with_payload=True
            ).points
            hits.extend((kind, point) for point in points)
        hits.sort(key=lambda hit: hit[1].score, reverse=True)
        return hits[:limit]

    def delete(self, ids: list[int]) -> None:
        self._delete(self.collection_name, ids)

    def delete_images(self, ids: list[int]) -> None:
        self._delete(self.image_collection, ids)

    def delete_document(self, doc_id: int) -> None:
        """删除一篇文档的全部向量。按 payload 里的 doc_id 过滤，覆盖文本/图片集合以及所有模型版本的集合。"""
        selector = models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]))
        for collection in self.client.get_collections().collections:
            self.client.delete(collection.name, points_selector=selector)

    def close(self) -> None:
        self.client.close()

    def count(self) -> int:
        return self._count(self.collection_name)

    def count_images(self) -> int:
        return self._count(self.image_collection)

    def _upsert(self, collection: str, ids: list[int], vectors: np.ndarray, payloads: list[dict]) -> None:
        if not ids:
            return
        self.client.upsert(
            collection,
            points=[
                models.PointStruct(id=int(i), vector=v.tolist(), payload=p)
                for i, v, p in zip(ids, vectors, payloads)
            ],
        )

    def _delete(self, collection: str, ids: list[int]) -> None:
        if ids:
            self.client.delete(collection, points_selector=ids)

    def _count(self, collection: str) -> int:
        return int(self.client.count(collection, exact=True).count)
