from __future__ import annotations

from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

Hit = tuple[str, models.ScoredPoint]


class VectorStore:
    """Text chunk vectors and image vectors live in two collections with the same dimension; searches are merged and sorted."""

    def __init__(self, directory: str | Path, collection_name: str | None = None, dim: int | None = None):
        """Without collection_name the store can only delete by doc_id: no collections are created and the embedding model is not needed."""
        self.collection_name = collection_name
        self.image_collection = f"{collection_name}_images" if collection_name else None
        Path(directory).mkdir(parents=True, exist_ok=True)
        # path selects local file mode; location would parse the Windows drive letter C: as a URL scheme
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
        """Delete every vector of a document. Filters on the payload doc_id, covering the text/image collections and collections of all model versions."""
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
