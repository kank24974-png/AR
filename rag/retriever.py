from __future__ import annotations

from dataclasses import dataclass

from rag.embedding import Embedder
from rag.vector_store import VectorStore
from utils import REPO_BGE
import os
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import CrossEncoder
import torch
from utils import download_model, BATCH_SIZE, MAX_LENGTH


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: int | None
    doc_id: int
    score: float
    text: str
    source: str = ""
    kind: str = "text"
    image_id: int | None = None
    caption: str = ""  # image only: caption (same as text)
    image: bytes | None = None  # image only: PNG data
    rerank_score: float | None = None  # text only: rerank model score (sort key)


class Retriever:
    def __init__(self, vector_store: VectorStore, embedder: Embedder, top_k: int, threshold: float):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.threshold = threshold

    def search(self, question: str) -> list[RetrievalResult]:
        """Stage 1: search the text and image collections, merge, keep the top_k by similarity."""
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
                        caption=str(hit.payload["text"]),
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
    def __init__(self, model_name: str = REPO_BGE, model_path=None):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if not os.path.exists(model_path):
            download_model(model_name,model_path)
        self.model_prefix=model_path.split("/")[1].split('-')[0]
        if self.model_prefix=='bge':
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).to(self.device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.model_prefix=='Qwen3':
            self.model = CrossEncoder(model_path)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self.model_prefix=='bge':
            return self._score_pairs([[query, p] for p in passages])
        if self.model_prefix=='Qwen3':
            return self.model.predict([query,passage] for passage in passages)

    def _score_pairs(self, pairs: list[list[str]]) -> list[float]:
        scores: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), BATCH_SIZE):
                batch = self.tokenizer(
                    pairs[i : i + BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                score=self.model(**batch).logits.view(-1).float().cpu().tolist()
                print(f"The {i}th batch scores: ")
                print(score)
                scores.extend(score)
        return scores

    def rerank(self, query: str, passages: list[str], top_n=1):
        scores=self.score(query,passages)
        idx=np.argsort(scores)[::-1]
        sorted_passages=passages[idx]
        return sorted_passages[:top_n], [scores[i] for i in idx[:top_n]]

