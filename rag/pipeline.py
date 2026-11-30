from __future__ import annotations

import hashlib
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from rag.chunker import SemanticChunker
from rag.cleaning import clean_text
from rag.config import Settings
from rag.embedding import SentenceTransformerEmbedder
from rag.loaders import PdfImage, SUPPORTED_TYPES, _TYPE_BY_SUFFIX, load_text, parse_file
from rag.retriever import Reranker, RetrievalResult, Retriever
from rag.storage import SQLiteStore
from rag.vector_store import VectorStore


@dataclass(frozen=True)
class IngestResult:
    doc_id: int
    num_chunks: int
    num_images: int = 0


def expand_paths(paths: Sequence[str | Path]) -> list[Path]:
    """文件夹替换为其中（递归）所有支持格式的文件，其余原样返回。"""
    files = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files.extend(sorted(f for f in path.rglob("*") if _TYPE_BY_SUFFIX.get(f.suffix.lower()) in SUPPORTED_TYPES))
        else:
            files.append(path)
    return files


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = SQLiteStore(self.settings.db_path)
        self._embedder = None
        self._vector_store = None
        self._chunker = None
        self._reranker = None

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

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            s = self.settings
            self._reranker = Reranker(s.rerank_model, s.rerank_model_path)
        return self._reranker

    def ingest_file(self, path: str | Path) -> IngestResult:
        raw, file_type, images = parse_file(path)
        return self._ingest(raw, file_type, source=str(path), title=Path(path).stem, images=images)

    def add_files(self, paths: Sequence[str | Path]) -> list[IngestResult]:
        """批量入库：解析、分块、提取图片，文本块与图片分别嵌入后写入 SQLite 和 Qdrant。

        paths 中可以是文件，也可以是文件夹（递归取其中所有支持格式的文件）。返回值与展开后的文件一一对应。
        """
        return [self.ingest_file(path) for path in expand_paths(paths)]

    def ingest_text(self, text: str, file_type: str = "txt", title: str = "用户输入") -> IngestResult:
        raw, file_type = load_text(text, file_type)
        return self._ingest(raw, file_type, source="<text>", title=title)

    def _ingest(
        self, raw: str, file_type: str, source: str, title: str, images: Sequence[PdfImage] = ()
    ) -> IngestResult:
        content = clean_text(raw)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        model = self.embedder.model_name

        existing = self.store.find_document_by_hash(content_hash)
        if existing is not None:
            doc_id = int(existing["id"])
            # 旧版本库中没有图片时 image_models 为空集，同样视为已用当前模型处理过
            if self.store.chunk_models(doc_id) == {model} and self.store.image_models(doc_id) <= {model}:
                return IngestResult(doc_id, len(self.store.list_chunk_ids(doc_id)), len(self.store.list_image_ids(doc_id)))

        chunks = self.chunker.split(content)
        vectors = self.embedder.embed(chunks)
        image_vectors = self.embedder.embed_images([(img.data, img.caption) for img in images]) if images else None

        if existing:
            self.vector_store.delete(self.store.list_chunk_ids(doc_id))
            self.vector_store.delete_images(self.store.list_image_ids(doc_id))
            self.store.delete_chunks(doc_id)
            self.store.delete_images(doc_id)
            self.store.update_document(doc_id, source, title, file_type, content)
        else:
            doc_id = self.store.insert_document(source, title, file_type, content, content_hash)

        chunk_ids = self.store.insert_chunks(doc_id, chunks, model)
        self.vector_store.upsert(chunk_ids, vectors, [{"doc_id": doc_id, "text": text} for text in chunks])
        image_ids = self.store.insert_images(doc_id, [(img.page, img.caption, img.data) for img in images], model)
        self.vector_store.upsert_images(
            image_ids,
            image_vectors,
            [{"doc_id": doc_id, "page": img.page, "text": img.caption or "[图片]"} for img in images],
        )
        return IngestResult(doc_id, len(chunks), len(images))

    def get_image(self, image_id: int) -> bytes:
        return bytes(self.store.get_image(image_id)["data"])

    def list_documents(self) -> list:
        return self.store.list_documents()

    def delete_document(self, doc_id: int) -> bool:
        """删除一篇文档及其全部分块和图片（SQLite 与 Qdrant）。返回是否找到了该文档。"""
        if self.store.get_document(doc_id) is None:
            return False
        if self._vector_store is not None:
            self._vector_store.delete_document(doc_id)
        else:
            # 向量库还没打开时不走 vector_store 属性，避免为了取集合名而加载嵌入模型
            with closing(VectorStore(self.settings.qdrant_dir)) as store:
                store.delete_document(doc_id)
        self.store.delete_document(doc_id)
        return True

    def delete_file(self, path: str | Path) -> list[int]:
        """删除某个文件入库产生的文档（同一内容可能对应多条记录），返回被删除的文档 ID。"""
        doc_ids = [int(row["id"]) for row in self.store.find_documents_by_source(str(path))]
        for doc_id in doc_ids:
            self.delete_document(doc_id)
        return doc_ids

    def delete_files(self, paths: Sequence[str | Path]) -> list[int]:
        """批量删除：每个路径对应的文档、分块、图片（含 PNG 数据）以及 Qdrant 中全部向量。返回被删除的文档 ID。"""
        return [doc_id for path in paths for doc_id in self.delete_file(path)]

    def close(self) -> None:
        if self._vector_store is not None:
            self._vector_store.close()
        self.store.close()

    def query(
        self, questions: Sequence[str], top_k: int | None = None, top_n: int | None = None
    ) -> list[list[RetrievalResult]]:
        """两阶段检索，对每个问题返回结果列表（与输入顺序一一对应）。

        第一阶段：向量检索（文本 + 图片）按相似度保留前 top_k 条，低于 retrieval_threshold 的丢弃；
        第二阶段：其中的文本进入重排，保留前 top_n 条；图片不重排，按相似度直接排在重排后的文本后面。
        图片结果带 caption（图注）和 image（PNG 字节），文本结果带 text 和来源。
        """
        s = self.settings
        retriever = Retriever(self.vector_store, self.embedder, top_k or s.top_k, s.retrieval_threshold)
        top_n = top_n or s.top_n
        sources: dict[int, str] = {}
        output = []
        for question in questions:
            hits = retriever.search(question)
            results = self._rerank(question, [h for h in hits if h.kind == "text"], top_n)
            results += [h for h in hits if h.kind == "image"]
            for i, r in enumerate(results):
                source = sources.setdefault(r.doc_id, self.store.get_document(r.doc_id)["source"])
                image = self.get_image(r.image_id) if r.kind == "image" else None
                results[i] = replace(r, source=source, image=image)
            output.append(results)
        return output

    def _rerank(self, question: str, results: list[RetrievalResult], top_n: int) -> list[RetrievalResult]:
        """调用 Reranker.rerank(query, passages, top_n)：只传文本，返回按重排分数降序的前 top_n 条结果。"""
        if not results:
            return []
        passages = np.array([r.text for r in results], dtype=object)
        ranked, scores = self.reranker.rerank(question, passages, top_n)
        by_text: dict[str, list[RetrievalResult]] = {}
        for r in results:
            by_text.setdefault(r.text, []).append(r)
        return [replace(by_text[p].pop(0), rerank_score=float(score)) for p, score in zip(ranked, scores)]
