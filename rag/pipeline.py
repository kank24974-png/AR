from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from rag.chunker import SemanticChunker
from rag.cleaning import clean_text
from rag.config import Settings
from rag.embedding import SentenceTransformerEmbedder
from rag.loaders import load_file, load_text
from rag.retriever import Reranker, RetrievalResult, Retriever
from rag.storage import SQLiteStore
from rag.vector_store import VectorStore


@dataclass(frozen=True)
class IngestResult:
    doc_id: int
    num_chunks: int


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = SQLiteStore(self.settings.db_path)
        self._embedder = None
        self._vector_store = None
        self._chunker = None

    @property
    def embedder(self):
        if self._embedder is None:
            s = self.settings
            self._embedder = SentenceTransformerEmbedder(
                s.embedding_model, s.embedding_device, s.embedding_batch_size, s.hf_endpoint
            )
        return self._embedder

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            s = self.settings
            self._vector_store = VectorStore(
                s.qdrant_dir, s.collection_name(self.embedder.model_name), self.embedder.dim
            )
        return self._vector_store

    @property
    def chunker(self) -> SemanticChunker:
        if self._chunker is None:
            self._chunker = SemanticChunker(self.embedder, self.settings.chunk_threshold)
        return self._chunker

    def ingest_file(self, path: str | Path) -> IngestResult:
        raw, file_type = load_file(path)
        return self._ingest(raw, file_type, source=str(path), title=Path(path).stem)

    def ingest_text(self, text: str, file_type: str = "txt", title: str = "用户输入") -> IngestResult:
        raw, file_type = load_text(text, file_type)
        return self._ingest(raw, file_type, source="<text>", title=title)

    def _ingest(self, raw: str, file_type: str, source: str, title: str) -> IngestResult:
        content = clean_text(raw)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        existing = self.store.find_document_by_hash(content_hash)
        if existing is not None:
            doc_id = int(existing["id"])
            if self.store.chunk_models(doc_id) == {self.embedder.model_name}:
                return IngestResult(doc_id, len(self.store.list_chunk_ids(doc_id)))

        chunks = self.chunker.split(content)
        vectors = self.embedder.embed(chunks)

        if existing:
            self.vector_store.delete(self.store.list_chunk_ids(doc_id))
            self.store.delete_chunks(doc_id)
            self.store.update_document(doc_id, source, title, file_type, content)
        else:
            doc_id = self.store.insert_document(source, title, file_type, content, content_hash)

        chunk_ids = self.store.insert_chunks(doc_id, chunks, self.embedder.model_name)
        self.vector_store.upsert(
            chunk_ids, vectors, [{"doc_id": doc_id, "text": text} for text in chunks]
        )
        return IngestResult(doc_id, len(chunks))

    def close(self) -> None:
        if self._vector_store is not None:
            self._vector_store.close()
        self.store.close()

    def query(self, question: str) -> list[RetrievalResult]:
        s = self.settings
        retriever = Retriever(self.vector_store, self.embedder, s.top_k, s.retrieval_threshold)
        results = Reranker(s.rerank_threshold).rerank(question, retriever.search(question))
        sources = {}
        for r in results:
            if r.doc_id not in sources:
                sources[r.doc_id] = self.store.get_document(r.doc_id)["source"]
        return [replace(r, source=sources[r.doc_id]) for r in results]
