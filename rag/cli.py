from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rag.config import Settings
from rag.loaders import SUPPORTED_TYPES
from rag.pipeline import RAGPipeline, expand_paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag", description="领域检索增强（RAG）：导入文档并检索最相关的分块")
    parser.add_argument("--data-dir", help="数据目录（SQLite 与 Qdrant 存储），默认 ./data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="导入文档：json / markdown / txt / html / pdf；也可以传文件夹，导入其中所有支持的文件")
    p_ingest.add_argument("paths", nargs="*", help="文件或文件夹路径")
    p_ingest.add_argument("--text", help="直接导入一段文本")
    p_ingest.add_argument("--file-type", default="txt", choices=SUPPORTED_TYPES, help="--text 的格式")

    p_list = sub.add_parser("list", help="列出数据库中的文档：ID、来源、分块数、图片数")

    p_delete = sub.add_parser("delete", help="从数据库删除文档（连同分块、图片和向量）")
    p_delete.add_argument("paths", nargs="*", help="入库时使用的文件路径")
    p_delete.add_argument("--doc-id", type=int, nargs="+", help="按文档 ID 删除")

    p_query = sub.add_parser("query", help="检索与问题最相关的分块")
    p_query.add_argument("question")
    p_query.add_argument("--top-k", type=int, help="第一阶段检索保留的条数（文本 + 图片）")
    p_query.add_argument("--top-n", type=int, help="重排后保留的文本条数")
    p_query.add_argument("--threshold", type=float, help="检索相似度阈值")

    args = parser.parse_args(argv)
    overrides = {}
    if args.data_dir:
        overrides["data_dir"] = Path(args.data_dir)
    if args.command == "query":
        if args.top_k is not None:
            overrides["top_k"] = args.top_k
        if args.top_n is not None:
            overrides["top_n"] = args.top_n
        if args.threshold is not None:
            overrides["retrieval_threshold"] = args.threshold
    settings = replace(Settings.from_env(), **overrides)

    try:
        pipeline = RAGPipeline(settings)
        try:
            if args.command == "ingest":
                _ingest(pipeline, args)
            elif args.command == "list":
                _list(pipeline)
            elif args.command == "delete":
                _delete(pipeline, args)
            else:
                _query(pipeline, settings, args)
        finally:
            pipeline.close()
    except (ValueError, OSError) as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)


def _ingest(pipeline: RAGPipeline, args) -> None:
    if not args.paths and args.text is None:
        raise ValueError("请提供文件路径，或使用 --text 传入文本")
    results = []
    if args.text is not None:
        results.append((args.text, pipeline.ingest_text(args.text, args.file_type)))
    files = expand_paths(args.paths)
    results.extend(zip(files, pipeline.add_files(files)))

    for source, r in results:
        shown = source[:20] + "..." if len(source) > 20 else source
        print(f"已入库 文档#{r.doc_id}  {r.num_chunks} 个分块  {r.num_images} 张图片  {shown}")
    print(f"设备: {pipeline.embedder.device}  模型: {pipeline.embedder.model_name}")


def _list(pipeline: RAGPipeline) -> None:
    docs = pipeline.list_documents()
    print(f"共 {len(docs)} 篇文档")
    for d in docs:
        print(f"文档#{d['id']}  {d['num_chunks']} 个分块  {d['num_images']} 张图片  {d['file_type']}  {d['source']}")


def _delete(pipeline: RAGPipeline, args) -> None:
    if not args.paths and not args.doc_id:
        raise ValueError("请提供要删除的文件路径，或使用 --doc-id 指定文档 ID")
    deleted = [doc_id for doc_id in args.doc_id if pipeline.delete_document(doc_id)]
    missing = [doc_id for doc_id in args.doc_id if doc_id not in deleted]
    for path in args.paths:
        ids = pipeline.delete_files([path])
        deleted.extend(ids)
        print(f"{path}: {'已删除文档 ' + ', '.join(f'#{i}' for i in ids) if ids else '数据库中没有该文件'}")
    if deleted:
        print(f"已删除文档 " + ", ".join(f"#{i}" for i in deleted))
    if missing:
        print(f"未找到文档 " + ", ".join(f"#{i}" for i in missing))


def _query(pipeline: RAGPipeline, settings: Settings, args) -> None:
    results = pipeline.query([args.question], top_k=args.top_k, top_n=args.top_n)[0]
    print(
        f"共 {len(results)} 条结果（检索保留 {settings.top_k} 条，重排后文本 {settings.top_n} 条，"
        f"相似度阈值 {settings.retrieval_threshold}）"
    )
    for i, r in enumerate(results, 1):
        preview = r.text.replace("\n", " ")
        preview = preview[:80] + "..." if len(preview) > 80 else preview
        if r.kind == "image":
            path = settings.data_dir / "images" / f"image_{r.image_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.image)
            print(f"[{i}] 相似度 {r.score:.3f}  文档#{r.doc_id}  图片#{r.image_id}  来源 {r.source}")
            print(f"    图注: {preview}")
            print(f"    图片已保存: {path}")
        else:
            print(f"[{i}] 相似度 {r.score:.3f}  文档#{r.doc_id}  分块#{r.chunk_id}  来源 {r.source}")
            print(f"    {preview}")
