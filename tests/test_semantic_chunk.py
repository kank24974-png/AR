"""对单个 PDF 执行项目定义的语义分块（切句 → 相邻句相似度 → 低于阈值处切分），打印分块结果；
同时提取 PDF 内嵌图片，打印页码与图注，并把图片保存到 logs 目录。

用法: python tests/test_semantic_chunk.py [pdf路径]   （默认 dataset/cs.AI/2509.23796v1.pdf）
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
    lines = [f"提取图片: {len(images)} 张（已保存到 {out_dir}）"]
    for n, img in enumerate(images, 1):
        path = out_dir / f"image_{n:03d}_p{img.page}.png"
        path.write_bytes(img.data)
        width, height = Image.open(io.BytesIO(img.data)).size
        lines.append(f"图片 {n:3d} | 第 {img.page} 页 | {width}x{height} | {len(img.data)} 字节 | 图注: {img.caption or '无'}")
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
    # 与 SemanticChunker.split 相同的规则：第 i-1 句与第 i 句相似度低于阈值，则第 i 句另起一块
    sims = [cosine(vectors[i - 1], vectors[i]) for i in range(1, len(sentences))]
    cuts = [i for i in range(1, len(sentences)) if sims[i - 1] < settings.chunk_threshold]
    chunks = chunker.split(content)
    assert len(chunks) == len(cuts) + 1, "切分点数量与 SemanticChunker.split 的结果不一致"

    lengths = [len(c) for c in chunks]
    sizes = [b - a for a, b in zip([0] + cuts, cuts + [len(sentences)])]
    lines = [
        f"文件: {pdf}",
        f"模型: {embedder.model_name}  设备: {embedder.device}  分块阈值: {settings.chunk_threshold}",
        f"清洗后 {len(content)} 字符 -> {len(sentences)} 句 -> {len(chunks)} 个分块",
        f"每块句数: 最少 {min(sizes)} / 平均 {sum(sizes) / len(sizes):.1f} / 最多 {max(sizes)}",
        f"每块字符: 最短 {min(lengths)} / 平均 {sum(lengths) / len(lengths):.0f} / 最长 {max(lengths)}",
        "=" * 80,
    ]
    start = 0
    for n, (chunk, end) in enumerate(zip(chunks, cuts + [len(sentences)]), 1):
        boundary = "首块" if start == 0 else f"{sims[start - 1]:.3f} < {settings.chunk_threshold}，在此切分"
        lines.append(
            f"块 {n:3d} | 第 {start + 1}-{end} 句（{end - start} 句）| {len(chunk)} 字符 | 边界相似度: {boundary}"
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
    print(f"结果已写入 {out_path}")
    return report


if __name__ == "__main__":
    test_semantic_chunk(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF)
