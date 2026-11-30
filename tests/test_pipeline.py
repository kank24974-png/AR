"""端到端评测脚本，运行方式：myenv/Scripts/python tests/test_pipeline.py

把 dataset/cs.AI 下前 10 个 PDF 入库，用 tests/sample.json 的问题检索，输出：
  log/chunks.txt     语义分片结果：每篇文档的全部分块
  log/retrieval.txt  检索结果（重排前：第一阶段向量检索，文本 + 图片）
  log/rerank.txt     重排后的最终结果
  log/images/        检索到的图片（PNG）
  output.txt         每个问题、检索到的内容、正确内容
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf

from rag import RAGPipeline, Settings
from rag.config import BASE_DIR
from rag.retriever import RetrievalResult, Retriever

DATASET_SUBDIR = "cs.AI"
NUM_PDFS = 10
TOP_K = 10  # 第一阶段保留条数（文本 + 图片）
TOP_N = 5  # 重排后保留的文本条数
DATA_DIR = BASE_DIR / "data_csai_top10"
LOG_DIR = BASE_DIR / "log"
IMAGE_DIR = LOG_DIR / "images"
OUTPUT_PATH = BASE_DIR / "output.txt"
SAMPLES_PATH = BASE_DIR / "tests" / "sample.json"


def dump(path: Path, lines: list[str], echo: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if echo:
        print("\n".join(lines))


def indent(text: str, width: int = 4) -> str:
    return (" " * width + text).replace("\n", "\n" + " " * width)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _name(pipeline: RAGPipeline, doc_id: int, cache: dict) -> str:
    if doc_id not in cache:
        cache[doc_id] = Path(pipeline.store.get_document(doc_id)["source"]).name
    return cache[doc_id]


def chunk_report(pipeline: RAGPipeline, docs: list[tuple[Path, int]]) -> list[str]:
    lines = []
    for path, doc_id in docs:
        chunks = pipeline.store.list_chunks(doc_id)
        lines.append(f"文档#{doc_id}  {path.name}  {len(chunks)} 个分块")
        for c in chunks:
            lines.append(f"  [分块 {c['chunk_index']}]  {len(c['text'])} 字符")
            lines.append(indent(c["text"]))
        lines.append("")
    return lines


def describe(hits: list[RetrievalResult], pipeline: RAGPipeline, sample_id: int) -> list[str]:
    names: dict = {}
    lines = []
    for i, h in enumerate(hits, 1):
        head = f"[{i}] {h.kind}  相似度 {h.score:.3f}"
        if h.rerank_score is not None:
            head += f"  重排 {h.rerank_score:.3f}"
        lines.append(f"{head}  文档#{h.doc_id}  {_name(pipeline, h.doc_id, names)}")
        if h.kind == "image":
            lines.append(f"    图注: {h.caption}")
            lines.append(f"    图片: images/q{sample_id}_img{h.image_id}.png")
        else:
            lines.append(f"    分块#{h.chunk_id}:")
            lines.append(indent(h.text))
    return lines


def count(results: list[RetrievalResult]) -> str:
    return f"共 {len(results)} 条（文本 {sum(h.kind == 'text' for h in results)}，图片 {sum(h.kind == 'image' for h in results)}）"


def main() -> None:
    pdfs = sorted((BASE_DIR / "dataset" / DATASET_SUBDIR).rglob("*.pdf"))[:NUM_PDFS]
    if not pdfs:
        raise FileNotFoundError(f"dataset/{DATASET_SUBDIR} 下没有 PDF")
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    pymupdf.TOOLS.mupdf_display_errors(False)

    if LOG_DIR.exists():
        shutil.rmtree(LOG_DIR)
    IMAGE_DIR.mkdir(parents=True)

    pipeline = RAGPipeline(replace(Settings.from_env(), data_dir=DATA_DIR))
    try:
        print(
            f"数据目录 {DATA_DIR.name}  PDF {len(pdfs)} 个（{DATASET_SUBDIR}）"
            f"  嵌入模型 {pipeline.embedder.model_name}  设备 {pipeline.embedder.device}"
        )
        docs, start = [], time.time()
        for i, path in enumerate(pdfs, 1):
            t = time.time()
            r = pipeline.ingest_file(path)
            docs.append((path, r.doc_id))
            print(f"[{i}/{len(pdfs)}] {path.name}: 文档#{r.doc_id}  {r.num_chunks} 个分块  {r.num_images} 张图片  {time.time() - t:.0f}s")
        print(f"入库完成，耗时 {time.time() - start:.0f}s")
        dump(LOG_DIR / "chunks.txt", chunk_report(pipeline, docs))
        print(f"语义分片结果: {LOG_DIR / 'chunks.txt'}")

        retriever = Retriever(pipeline.vector_store, pipeline.embedder, TOP_K, pipeline.settings.retrieval_threshold)
        retrieval_lines, rerank_lines, output_lines = [], [], []
        hit_count = 0
        for sample in samples:
            hits = retriever.search(sample["question"])
            final = pipeline.query([sample["question"]], top_k=TOP_K, top_n=TOP_N)[0]
            for h in final:
                if h.kind == "image":
                    (IMAGE_DIR / f"q{sample['id']}_img{h.image_id}.png").write_bytes(h.image)

            quotes = [s["quote"] for s in sample["sources"]]
            hit = any(_normalize(q) in _normalize(h.text) for q in quotes for h in final)
            hit_count += hit
            header = f"样本 {sample['id']}  问题: {sample['question']}"
            retrieval_lines += [header, f"  [重排前] {count(hits)}", *describe(hits, pipeline, sample["id"]), ""]
            rerank_lines += [header, f"  [重排后] {count(final)}", *describe(final, pipeline, sample["id"]), ""]
            output_lines += [
                "=" * 60,
                f"样本 {sample['id']}",
                f"问题: {sample['question']}",
                "",
                "[正确内容]",
                f"  回答: {sample['answer']}",
                "  来源:",
                *[f"    第{s['page']}页 {s['section']}: {s['quote']}" for s in sample["sources"]],
                "",
                f"[检索结果] {count(final)}  quote {'命中' if hit else '未命中'}",
                *describe(final, pipeline, sample["id"]),
                "",
            ]
            print(f"样本 {sample['id']}: 重排前 {len(hits)} 条 -> 重排后 {len(final)} 条  quote {'命中' if hit else '未命中'}")

        summary = f"quote 命中: {hit_count}/{len(samples)}"
        for lines in (retrieval_lines, rerank_lines, output_lines):
            lines.append(summary)
        dump(LOG_DIR / "retrieval.txt", retrieval_lines)
        dump(LOG_DIR / "rerank.txt", rerank_lines)
        dump(OUTPUT_PATH, output_lines)
        print(f"\n检索（重排前）: {LOG_DIR / 'retrieval.txt'}")
        print(f"重排后:        {LOG_DIR / 'rerank.txt'}")
        print(f"最终结果:      {OUTPUT_PATH}")
        print(summary)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
