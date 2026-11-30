from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B"
    embedding_device: str = "auto"
    embedding_batch_size: int = 32
    hf_endpoint: str = field(
        default_factory=lambda: os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    )

    data_dir: Path = BASE_DIR / "data"
    collection_prefix: str = "chunks"

    # Both thresholds are calibrated on the cosine similarity distribution of Qwen3-Embedding:
    # adjacent sentences on the same topic mostly score above 0.40, relevant hits about 0.5~0.8,
    # irrelevant questions below 0.35. Recalibrate after switching the embedding model.
    chunk_threshold: float = 0.4
    # Number of results kept by the first retrieval stage (text + images) and the number of text results kept after reranking
    top_k: int = 5
    top_n: int = 5
    # Rerank model: rerank_model_path is where RAGPipeline loads it from (downloaded automatically if missing)
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_model_path: str = "model/bge-reranker-v2-m3"
    retrieval_threshold: float = 0.4
    rerank_threshold: float = 0.4

    @classmethod
    def from_env(cls) -> Settings:
        overrides = {}
        if model := os.environ.get("RAG_EMBEDDING_MODEL"):
            overrides["embedding_model"] = model
        if device := os.environ.get("RAG_EMBEDDING_DEVICE"):
            overrides["embedding_device"] = device
        if data_dir := os.environ.get("RAG_DATA_DIR"):
            overrides["data_dir"] = Path(data_dir)
        return cls(**overrides)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.db"

    @property
    def qdrant_dir(self) -> Path:
        return self.data_dir / "qdrant"

    def collection_name(self, embedding_model: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", embedding_model.lower()).strip("-")
        return f"{self.collection_prefix}_{slug}"
