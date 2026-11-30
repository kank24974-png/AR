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

    # 两个阈值按 Qwen3-Embedding 的余弦相似度分布校准：同话题相邻句多在 0.40 以上，
    # 相关问题命中约 0.5~0.8，无关问题低于 0.35。更换嵌入模型后需要重新校准。
    chunk_threshold: float = 0.4
    # 第一阶段检索保留条数（文本 + 图片）与重排后保留的文本条数
    top_k: int = 5
    top_n: int = 5
    # 重排模型：路径供 RAGPipeline 加载，model_path 需能下载（不存在时自动下载）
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
