"""End-to-end evaluation script. Run: myenv/Scripts/python tests/test_pipeline.py

Checks that dataset/cs.AI/2509.23796v1.pdf exists (downloads it from arXiv otherwise), ingests it and runs one query. Outputs:
  log/chunks.txt     semantic chunking result: every chunk of the document
  log/retrieval.txt  results before reranking (stage-1 vector search, text + images)
  log/rerank.txt     final results after reranking
  log/images/        retrieved images (PNG)
  output.txt         the question and the retrieved content
"""

from __future__ import annotations

import shutil
import ssl
import sys
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import certifi
import pymupdf

from rag import RAGPipeline, Settings
from rag.config import BASE_DIR
from rag.report import LOG_DIR, OUTPUT_PATH, QueryReport, indent

PDF_NAME = "2509.23796v1.pdf"
PDF_PATH = BASE_DIR / "dataset" / "cs.AI" / PDF_NAME
ARXIV_URL = f"https://arxiv.org/pdf/{Path(PDF_NAME).stem}"
QUESTION = "What is the only metric currently associated with Hard constraints in APSG's player modeling system"
TOP_K = 10  # results kept by stage 1 (text + images)
TOP_N = 5  # text results kept after reranking
DATA_DIR = BASE_DIR / "data_test"
CHUNKS_PATH = LOG_DIR / "chunks.txt"


def ensure_pdf(path: Path = PDF_PATH, url: str = ARXIV_URL) -> Path:
    """Download the PDF to path when it is missing (written as .part first and renamed when complete, so a partial file is never treated as downloaded)."""
    if path.is_file():
        print(f"PDF already present: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".pdf.part")
    print(f"PDF missing, downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    # Verification fails when the system certificate store lacks intermediates, so use the certifi bundle
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=120, context=context) as response, part.open("wb") as f:
        shutil.copyfileobj(response, f)
    part.replace(path)
    print(f"Downloaded: {path}  {path.stat().st_size / 1e6:.1f} MB")
    return path


def chunk_report(pipeline: RAGPipeline, doc_id: int) -> list[str]:
    chunks = pipeline.store.list_chunks(doc_id)
    lines = [f"doc#{doc_id}  {PDF_PATH.name}  {len(chunks)} chunks"]
    for c in chunks:
        lines.append(f"  [chunk {c['chunk_index']}]  {len(c['text'])} chars")
        lines.append(indent(c["text"]))
    return lines


def main() -> None:
    pdf = ensure_pdf()
    pymupdf.TOOLS.mupdf_display_errors(False)

    if LOG_DIR.exists():
        shutil.rmtree(LOG_DIR)
    LOG_DIR.mkdir()

    pipeline = RAGPipeline(replace(Settings.from_env(), data_dir=DATA_DIR))
    try:
        print(f"Data dir {DATA_DIR.name}  embedding model {pipeline.embedder.model_name}  device {pipeline.embedder.device}")
        t = time.time()
        r = pipeline.ingest_file(pdf)
        print(f"{pdf.name}: doc#{r.doc_id}  {r.num_chunks} chunks  {r.num_images} images  {time.time() - t:.0f}s")
        CHUNKS_PATH.write_text("\n".join(chunk_report(pipeline, r.doc_id)) + "\n", encoding="utf-8")
        print(f"Semantic chunks: {CHUNKS_PATH}")

        print(f"Question: {QUESTION}")
        hits = pipeline.search(QUESTION, TOP_K)
        final = pipeline.query([QUESTION], top_k=TOP_K, top_n=TOP_N)[0]
        report = QueryReport(pipeline)
        report.add(QUESTION, hits, final, label="q1")
        report.write()
        print(f"{len(hits)} results -> {len(final)} after rerank")
        for line in report.brief(final, "q1"):
            print(line)
        print(f"\nBefore rerank: {report.retrieval_path}")
        print(f"After rerank:  {report.rerank_path}")
        print(f"Final results: {OUTPUT_PATH}")
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
