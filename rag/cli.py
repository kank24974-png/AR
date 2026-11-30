from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rag.config import Settings
from rag.loaders import SUPPORTED_TYPES
from rag.pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag", description="领域检索增强（RAG）：导入文档并检索最相关的分块")
    parser.add_argument("--data-dir", help="数据目录（SQLite 与 Qdrant 存储），默认 ./data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="导入文档：json / markdown / txt / html / pdf")
    p_ingest.add_argument("paths", nargs="*", help="文件路径")
    p_ingest.add_argument("--text", help="直接导入一段文本")
    p_ingest.add_argument("--file-type", default="txt", choices=SUPPORTED_TYPES, help="--text 的格式")

    p_query = sub.add_parser("query", help="检索与问题最相关的分块")
    p_query.add_argument("question")
    p_query.add_argument("--top-k", type=int, help="最多返回条数")
    p_query.add_argument("--threshold", type=float, help="检索相似度阈值")

    args = parser.parse_args(argv)
    overrides = {}
    if args.data_dir:
        overrides["data_dir"] = Path(args.data_dir)
    if args.command == "query":
        if args.top_k is not None:
            overrides["top_k"] = args.top_k
        if args.threshold is not None:
            overrides["retrieval_threshold"] = args.threshold
    settings = replace(Settings.from_env(), **overrides)

    try:
        pipeline = RAGPipeline(settings)
        if args.command == "ingest":
            _ingest(pipeline, args)
        else:
            _query(pipeline, settings, args)
    except (ValueError, OSError) as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)


def _ingest(pipeline: RAGPipeline, args) -> None:
    if not args.paths and args.text is None:
        raise ValueError("请提供文件路径，或使用 --text 传入文本")
    results = []
    if args.text is not None:
        results.append((args.text, pipeline.ingest_text(args.text, args.file_type)))
    for path in args.paths:
        results.append((path, pipeline.ingest_file(path)))

    for source, r in results:
        shown = source[:20] + "..." if len(source) > 20 else source
        print(f"已入库 文档#{r.doc_id}  {r.num_chunks} 个分块  {r.num_images} 张图片  {shown}")
    print(f"设备: {pipeline.embedder.device}  模型: {pipeline.embedder.model_name}")


def _query(pipeline: RAGPipeline, settings: Settings, args) -> None:
    results = pipeline.query(args.question)
    print(f"共 {len(results)} 条结果（最多 {settings.top_k} 条，相似度阈值 {settings.retrieval_threshold}）")
    for i, r in enumerate(results, 1):
        preview = r.text.replace("\n", " ")
        preview = preview[:80] + "..." if len(preview) > 80 else preview
        kind = "图片" if r.kind == "image" else "分块"
        print(f"[{i}] 相似度 {r.score:.3f}  文档#{r.doc_id}  {kind}#{r.image_id if r.kind == 'image' else r.chunk_id}  来源 {r.source}")
        print(f"    {preview}")
