"""Run the project's semantic chunking (sentence split -> adjacent-sentence similarity -> split below the threshold) on a single PDF and print the chunks;
also extract the images embedded in the PDF, print page numbers and captions, and save the images to the logs directory.

Usage: python tests/test_semantic_chunk.py [pdf path]   (default dataset/cs.AI/2509.23796v1.pdf)
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from rag.chunker import SemanticChunker, cosine, split_sentences
from rag.cleaning import clean_text
from rag.config import BASE_DIR, Settings
from rag.embedding import SentenceTransformerEmbedder
from rag.loaders import extract_pdf_images, load_file

DEFAULT_PDF = BASE_DIR / "dataset" / "cs.AI" / "2509.23796v1.pdf"


def extract_images(pdf: Path, out_dir: Path) -> str:
    images = extract_pdf_images(pdf)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"Extracted images: {len(images)} (saved to {out_dir})"]
    for n, img in enumerate(images, 1):
        path = out_dir / f"image_{n:03d}_p{img.page}.png"
        path.write_bytes(img.data)
        width, height = Image.open(io.BytesIO(img.data)).size
        lines.append(f"Image {n:3d} | page {img.page} | {width}x{height} | {len(img.data)} bytes | caption: {img.caption or 'none'}")
    print("\n".join(lines))
    return "\n".join(lines)


def test_semantic_chunk(pdf: Path = DEFAULT_PDF) -> str:
    settings = Settings.from_env()
    embedder = SentenceTransformerEmbedder(
        settings.embedding_model, settings.embedding_device, settings.embedding_batch_size, settings.hf_endpoint
    )
    chunker = SemanticChunker(embedder, settings.chunk_threshold)

    raw, _ = load_file(pdf)
    content = clean_text(raw)
    sentences = split_sentences(content)
    vectors = embedder.embed([s.text for s in sentences])
    # Same rule as SemanticChunker.split: when sentence i-1 and sentence i are less similar than the threshold, sentence i starts a new chunk
    sims = [cosine(vectors[i - 1], vectors[i]) for i in range(1, len(sentences))]
    cuts = [i for i in range(1, len(sentences)) if sims[i - 1] < settings.chunk_threshold]
    chunks = chunker.split(content)
    assert len(chunks) == len(cuts) + 1, "Number of split points does not match the result of SemanticChunker.split"

    lengths = [len(c) for c in chunks]
    sizes = [b - a for a, b in zip([0] + cuts, cuts + [len(sentences)])]
    lines = [
        f"File: {pdf}",
        f"Model: {embedder.model_name}  device: {embedder.device}  chunk threshold: {settings.chunk_threshold}",
        f"{len(content)} chars after cleaning -> {len(sentences)} sentences -> {len(chunks)} chunks",
        f"Sentences per chunk: min {min(sizes)} / mean {sum(sizes) / len(sizes):.1f} / max {max(sizes)}",
        f"Chars per chunk: min {min(lengths)} / mean {sum(lengths) / len(lengths):.0f} / max {max(lengths)}",
        "=" * 80,
    ]
    start = 0
    for n, (chunk, end) in enumerate(zip(chunks, cuts + [len(sentences)]), 1):
        boundary = "first chunk" if start == 0 else f"{sims[start - 1]:.3f} < {settings.chunk_threshold}, split here"
        lines.append(
            f"Chunk {n:3d} | sentences {start + 1}-{end} ({end - start} sentences) | {len(chunk)} chars | boundary similarity: {boundary}"
        )
        lines.append(chunk)
        lines.append("-" * 80)
        start = end
    report = "\n".join(lines)
    print(report)

    out_path = BASE_DIR / "logs" / f"semantic_chunk_{Path(pdf).stem}.txt"
    out_path.parent.mkdir(exist_ok=True)
    image_report = extract_images(pdf, out_path.parent / f"semantic_chunk_{Path(pdf).stem}_images")
    out_path.write_text(report + "\n\n" + image_report + "\n", encoding="utf-8")
    print(f"Results written to {out_path}")
    return report


if __name__ == "__main__":
    test_semantic_chunk(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF)
