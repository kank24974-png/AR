from __future__ import annotations

import os
from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 32, hf_endpoint: str | None = None):
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = _resolve_device(device)
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dim = int(self.model.get_embedding_dimension())
        self._query_prompt = "query" if "query" in getattr(self.model, "prompts", {}) else None

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, prompt_name=self._query_prompt)

    def _encode(self, texts: list[str], prompt_name: str | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            prompt_name=prompt_name,
        ).astype(np.float32)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
