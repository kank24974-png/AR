from __future__ import annotations

import io
import os
from typing import Protocol

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, texts: list[str]) -> np.ndarray: ...

    def embed_images(self, images: list[tuple[bytes, str | None]]) -> np.ndarray: ...


IMAGE_BATCH_SIZE = 8


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 32, hf_endpoint: str | None = None):
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = _resolve_device(device)
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dim = int(self.model.get_embedding_dimension())
        prompts = getattr(self.model, "prompts", {}) or {}
        # Some models register an empty query prompt; keep the default prompt so query and document instructions stay consistent
        self._query_prompt = "query" if prompts.get("query") else None
        self._multimodal = self.model.supports("image")

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, prompt_name=self._query_prompt)

    def embed_images(self, images: list[tuple[bytes, str | None]]) -> np.ndarray:
        if not self._multimodal:
            return self._encode([caption or "[image]" for _, caption in images])
        inputs = []
        for data, caption in images:
            image = Image.open(io.BytesIO(data))
            inputs.append({"text": caption, "image": image} if caption else image)
        return self._encode(inputs, batch_size=min(self.batch_size, IMAGE_BATCH_SIZE))

    def _encode(
        self, inputs, batch_size: int | None = None, prompt_name: str | None = None
    ) -> np.ndarray:
        if not inputs:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            inputs,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            prompt_name=prompt_name,
        ).astype(np.float32)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
