"""Write the results of one or more queries to text files (shared by the `query` CLI and tests/test_pipeline.py):

  log/retrieval.txt  results of each question before reranking (stage-1 vector search, text + images)
  log/rerank.txt     final results of each question after reranking
  log/images/        images in the results (PNG), file name <label>_img<image id>.png
  output.txt         final results of each question, optionally with ground truth
"""

from __future__ import annotations

from pathlib import Path

from rag.config import BASE_DIR
from rag.retriever import RetrievalResult

LOG_DIR = BASE_DIR / "log"
OUTPUT_PATH = BASE_DIR / "output.txt"
PREVIEW_CHARS = 80


class QueryReport:
    def __init__(self, pipeline, log_dir: Path = LOG_DIR, output_path: Path = OUTPUT_PATH):
        self.pipeline = pipeline
        self.image_dir = log_dir / "images"
        self.retrieval_path = log_dir / "retrieval.txt"
        self.rerank_path = log_dir / "rerank.txt"
        self.output_path = output_path
        self._names: dict[int, str] = {}
        self.retrieval: list[str] = []
        self.rerank: list[str] = []
        self.output: list[str] = []

    def add(
        self,
        question: str,
        hits: list[RetrievalResult],
        final: list[RetrievalResult],
        label: str = "q1",
        truth: list[str] | None = None,
        note: str = "",
    ) -> None:
        """Record one question: hits are the stage-1 results, final the reranked results; truth holds ground-truth lines and note is appended to the result header."""
        header = f"{label}  Question: {question}"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        for h in final:
            if h.kind == "image":
                (self.image_dir / f"{label}_img{h.image_id}.png").write_bytes(h.image)
        self.retrieval += [header, f"  [Before rerank] {count(hits)}", *self.describe(hits, label), ""]
        self.rerank += [header, f"  [After rerank] {count(final)}", *self.describe(final, label), ""]
        self.output += ["=" * 60, label, f"Question: {question}"]
        if truth:
            self.output += ["", "[Ground truth]", *truth]
        self.output += ["", f"[Results] {count(final)}{note}", *self.describe(final, label), ""]

    def write(self, summary: str = "") -> None:
        """Overwrite the three files; summary, when given, is appended at the end."""
        tail = [summary] if summary else []
        for path, lines in (
            (self.retrieval_path, self.retrieval),
            (self.rerank_path, self.rerank),
            (self.output_path, self.output),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines + tail) + "\n", encoding="utf-8")

    def describe(self, results: list[RetrievalResult], label: str = "") -> list[str]:
        """Two lines per result: a header (kind, similarity, rerank score, document, source) and the body (text / caption + image path)."""
        lines = []
        for i, h in enumerate(results, 1):
            head = f"[{i}] {h.kind}  cos={h.score:.3f}"
            if h.rerank_score is not None:
                head += f"  rerank={h.rerank_score:.3f}"
            lines.append(f"{head}  doc#{h.doc_id}  {self._name(h.doc_id)}")
            if h.kind == "image":
                lines.append(f"    Caption: {h.caption}")
                if label:
                    lines.append(f"    Image: images/{label}_img{h.image_id}.png")
            else:
                lines.append(f"    Chunk#{h.chunk_id}:")
                lines.append(indent(h.text))
        return lines

    def brief(self, results: list[RetrievalResult], label: str = "") -> list[str]:
        """Compact form for the console: bodies are truncated to the first 80 characters."""
        lines = []
        for i, h in enumerate(results, 1):
            head = f"[{i}] {h.kind}  cos={h.score:.3f}"
            if h.rerank_score is not None:
                head += f"  rerank={h.rerank_score:.3f}"
            lines.append(f"{head}  doc#{h.doc_id}  {self._name(h.doc_id)}")
            if h.kind == "image":
                lines.append(f"    Caption: {preview(h.caption)}")
                if label:
                    lines.append(f"    Image: images/{label}_img{h.image_id}.png")
            else:
                lines.append(f"    Chunk#{h.chunk_id}: {preview(h.text)}")
        return lines

    def _name(self, doc_id: int) -> str:
        if doc_id not in self._names:
            self._names[doc_id] = Path(self.pipeline.store.get_document(doc_id)["source"]).name
        return self._names[doc_id]


def count(results: list[RetrievalResult]) -> str:
    return f"{len(results)} results (text {sum(h.kind == 'text' for h in results)}, image {sum(h.kind == 'image' for h in results)})"


def indent(text: str, width: int = 4) -> str:
    return (" " * width + text).replace("\n", "\n" + " " * width)


def preview(text: str) -> str:
    text = text.replace("\n", " ")
    return text[:PREVIEW_CHARS] + "..." if len(text) > PREVIEW_CHARS else text
