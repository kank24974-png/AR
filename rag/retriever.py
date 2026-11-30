from __future__ import annotations

from dataclasses import dataclass

from rag.embedding import Embedder
from rag.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: int | None
    doc_id: int
    score: float
    text: str
    source: str = ""
    kind: str = "text"
    image_id: int | None = None


class Retriever:
    def __init__(self, vector_store: VectorStore, embedder: Embedder, top_k: int, threshold: float):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.threshold = threshold

    def search(self, question: str) -> list[RetrievalResult]:
        vector = self.embedder.encode_query([question])[0]
        results = []
        for kind, hit in self.vector_store.search(vector, limit=self.top_k, score_threshold=self.threshold):
            if kind == "image":
                results.append(
                    RetrievalResult(
                        chunk_id=None,
                        doc_id=int(hit.payload["doc_id"]),
                        score=float(hit.score),
                        text=str(hit.payload["text"]),
                        kind="image",
                        image_id=int(hit.id),
                    )
                )
            else:
                results.append(
                    RetrievalResult(
                        chunk_id=int(hit.id),
                        doc_id=int(hit.payload["doc_id"]),
                        score=float(hit.score),
                        text=str(hit.payload["text"]),
                    )
                )
        return results


class Reranker:
    """重排模块：暂不实现，原样返回检索结果。"""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def rerank(self, question: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        return list(results)
