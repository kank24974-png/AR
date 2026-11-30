from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rag.config import Settings
from rag.loaders import SUPPORTED_TYPES
from rag.pipeline import RAGPipeline, expand_paths
from rag.report import QueryReport


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Domain retrieval (RAG): ingest documents and retrieve the most relevant chunks")
    parser.add_argument("--data-dir", help="data directory (SQLite and Qdrant storage), default ./data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="ingest documents: json / markdown / txt / html / pdf; a directory ingests every supported file inside it")
    p_ingest.add_argument("paths", nargs="*", help="file or directory paths")
    p_ingest.add_argument("--text", help="ingest a piece of text directly")
    p_ingest.add_argument("--file-type", default="txt", choices=SUPPORTED_TYPES, help="format of --text")

    p_list = sub.add_parser("list", help="list documents in the database: ID, source, chunks, images")

    p_delete = sub.add_parser("delete", help="delete documents from the database (with their chunks, images and vectors)")
    p_delete.add_argument("paths", nargs="*", help="file paths used at ingest time")
    p_delete.add_argument("--doc-id", type=int, nargs="+", help="delete by document ID")

    p_query = sub.add_parser("query", help="retrieve the chunks most relevant to a question")
    p_query.add_argument("question")
    p_query.add_argument("--top-k", type=int, help="results kept by stage 1 (text + images)")
    p_query.add_argument("--top-n", type=int, help="text results kept after reranking")
    p_query.add_argument("--threshold", type=float, help="retrieval similarity threshold")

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
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _ingest(pipeline: RAGPipeline, args) -> None:
    if not args.paths and args.text is None:
        raise ValueError("Provide file paths, or pass text with --text")
    results = []
    if args.text is not None:
        results.append((args.text, pipeline.ingest_text(args.text, args.file_type)))
    files = [str(p) for p in expand_paths(args.paths)]
    results.extend(zip(files, pipeline.add_files(files)))

    for source, r in results:
        shown = source[:20] + "..." if len(source) > 20 else source
        print(f"Ingested doc#{r.doc_id}  {r.num_chunks} chunks  {r.num_images} images  {shown}")
    print(f"Device: {pipeline.embedder.device}  Model: {pipeline.embedder.model_name}")


def _list(pipeline: RAGPipeline) -> None:
    docs = pipeline.list_documents()
    print(f"{len(docs)} documents")
    for d in docs:
        print(f"doc#{d['id']}  {d['num_chunks']} chunks  {d['num_images']} images  {d['file_type']}  {d['source']}")


def _delete(pipeline: RAGPipeline, args) -> None:
    if not args.paths and not args.doc_id:
        raise ValueError("Provide file paths to delete, or document IDs with --doc-id")
    deleted = [doc_id for doc_id in args.doc_id if pipeline.delete_document(doc_id)]
    missing = [doc_id for doc_id in args.doc_id if doc_id not in deleted]
    for path in args.paths:
        ids = pipeline.delete_files([path])
        deleted.extend(ids)
        print(f"{path}: {'deleted ' + ', '.join(f'#{i}' for i in ids) if ids else 'not in the database'}")
    if deleted:
        print("Deleted " + ", ".join(f"#{i}" for i in deleted))
    if missing:
        print("Not found " + ", ".join(f"#{i}" for i in missing))


def _query(pipeline: RAGPipeline, settings: Settings, args) -> None:
    top_k = args.top_k or settings.top_k
    top_n = args.top_n or settings.top_n
    hits = pipeline.search(args.question, top_k)
    results = pipeline.query([args.question], top_k, top_n)[0]
    report = QueryReport(pipeline)
    report.add(args.question, hits, results)
    report.write()
    print(
        f"{len(results)} results (stage 1 kept {top_k}, text after rerank {top_n}, "
        f"similarity threshold {settings.retrieval_threshold})"
    )
    for line in report.brief(results, "q1"):
        print(line)
    print(f"Before rerank: {report.retrieval_path}")
    print(f"After rerank:  {report.rerank_path}")
    print(f"Final results: {report.output_path} (images in {report.image_dir})")
