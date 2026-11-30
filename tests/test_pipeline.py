"""模拟测试：直接运行 `python tests/test_pipeline.py`，或 `pytest tests`。

设置 RAG_TEST_REAL_MODEL=0 可跳过需要嵌入模型的端到端测试。
`python tests/test_pipeline.py --dataset`：把 dataset/cs.AI 下前 100 个 PDF 入库，用 tests/sample.json 的样本检索并打印结果。
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pymupdf
from PIL import Image

from rag import RAGPipeline, Settings
from rag.chunker import SemanticChunker, split_sentences
from rag.cleaning import clean_text
from rag.config import BASE_DIR
from rag.loaders import EmptyContentError, UnsupportedFormatError, load_file, load_text
from rag.retriever import Reranker, Retriever

RUN_REAL_MODEL = os.environ.get("RAG_TEST_REAL_MODEL", "1") != "0"
DATASET_SUBDIR = "cs.AI"
DATASET_LIMIT = 100
SAMPLES_PATH = BASE_DIR / "tests" / "sample.json"

ASTRONOMY = (
    "# 天文学入门\n\n"
    "黑洞是引力极强、连光都无法逃逸的天体。黑洞的边界被称为事件视界。"
    "科学家通过吸积盘的辐射观测黑洞。事件视界望远镜拍摄了第一张黑洞照片。\n\n"
    "与此同时，地球上的海洋覆盖了约七成的地表。太平洋是最大的大洋。"
    "洋流调节着全球气候。海水盐度约为千分之三十五。"
)
COOKING = (
    "# 家常菜谱\n\n"
    "红烧肉的做法：五花肉切块，冷水下锅焯水。锅中炒糖色，放入肉块翻炒上色。"
    "加入生抽、老抽、料酒和香料，小火炖煮四十分钟。\n\n"
    "番茄炒蛋：鸡蛋打散炒至凝固盛出。番茄切块炒出汁水，再倒入鸡蛋翻炒。"
    "最后加盐调味即可。"
)
PYTHON = (
    "# Python 笔记\n\n"
    "Python 的列表推导式可以简洁地生成列表。字典推导式用于生成字典。"
    "生成器表达式节省内存。\n\n"
    "装饰器是一种在不修改函数源码的情况下增强函数的方法。"
    "装饰器本质上是一个接受函数并返回函数的高阶函数。"
)
MEDICINE = {
    "title": "高血压科普",
    "sections": [
        {"heading": "定义", "body": "高血压指动脉血压持续升高的慢性疾病。"},
        {"heading": "危害", "body": "长期高血压会损害心脏、肾脏和脑血管。"},
    ],
}
HISTORY = """
<html><head><title>唐朝</title><style>body{color:red}</style></head>
<body><h1>唐朝历史</h1>
<p>唐朝是中国历史上的强盛朝代。长安是当时的国际大都市。</p>
<script>alert(1)</script>
<p>科举制度在唐朝进一步完善。诗歌在唐朝达到鼎盛。</p>
</body></html>
"""
LAW = "合同法规定了合同的订立、效力和履行。违约方需要承担违约责任。"

# 文件名 -> 内容（dict 为 JSON，以 .html 结尾为 HTML 字符串，其余为纯文本）
TOPICS = {
    "astronomy.md": ASTRONOMY,
    "cooking.txt": COOKING,
    "python.md": PYTHON,
    "medicine.json": MEDICINE,
    "history.html": HISTORY,
    "law.pdf": LAW,
}
QUESTIONS = [
    ("黑洞的事件视界是什么？", "astronomy.md", "黑洞"),
    ("红烧肉怎么炖？", "cooking.txt", "红烧肉"),
    ("什么是装饰器？", "python.md", "装饰器"),
    ("高血压有什么危害？", "medicine.json", "高血压"),
    ("科举制度在哪个朝代完善？", "history.html", "科举"),
    ("违约要承担什么责任？", "law.pdf", "违约"),
]


class TopicEmbedder:
    """测试用的假嵌入模型：含「猫」的句子 -> [1,0]，其余 -> [0,1]。"""

    model_name = "fake-topic"
    dim = 2

    def embed(self, texts):
        return np.array([[1.0, 0.0] if "猫" in t else [0.0, 1.0] for t in texts], dtype=np.float32)

    def encode_query(self, texts):
        return self.embed(texts)


def make_pdf(path: Path, text: str, image_png: bytes | None = None) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 300), text, fontname="china-s", fontsize=12)
        if image_png is not None:
            page.insert_image(pymupdf.Rect(100, 350, 300, 500), stream=image_png)
            page.insert_text((100, 520), "图 1 合同示意图", fontname="china-s", fontsize=12)
        doc.save(path)


def make_png(size: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (30, 120, 220)).save(buf, "PNG")
    return buf.getvalue()


def write_corpus(tmp: Path) -> dict[str, Path]:
    paths = {}
    for name, content in TOPICS.items():
        path = tmp / "corpus" / name
        path.parent.mkdir(exist_ok=True)
        if name.endswith(".pdf"):
            make_pdf(path, content, make_png())
        elif name.endswith(".json"):
            path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
        else:
            path.write_text(content, encoding="utf-8")
        paths[name] = path
    return paths


def test_split_sentences():
    text = "黑洞无法逃逸。光也会被吞没！什么是事件视界？Pi is 3.14. It is small.\n# 标题"
    assert [s.text for s in split_sentences(text)] == [
        "黑洞无法逃逸。",
        "光也会被吞没！",
        "什么是事件视界？",
        "Pi is 3.14.",
        "It is small.",
        "# 标题",
    ]
    assert split_sentences("   \n\n  ") == []


def test_semantic_chunker():
    text = "小猫在晒太阳。猫咪喜欢睡觉。今天股市大涨。投资者很开心。"
    chunker = SemanticChunker(TopicEmbedder(), threshold=0.5)
    assert chunker.split(text) == ["小猫在晒太阳。猫咪喜欢睡觉。", "今天股市大涨。投资者很开心。"]
    assert chunker.split("只有一句话。") == ["只有一句话。"]


def test_clean_text():
    assert clean_text("  a   b \t c  \r\n\r\n\r\n\n d\x00\u200b ") == "a b c\n\nd"
    try:
        clean_text(" \n\t ")
        assert False, "空文本应报错"
    except EmptyContentError:
        pass


def test_loaders(tmp_path):
    (tmp_path / "a.txt").write_bytes("你好世界".encode("gb18030"))
    assert load_file(tmp_path / "a.txt") == ("你好世界", "txt")

    (tmp_path / "b.json").write_text(json.dumps({"k": "v", "n": [1, 2]}), encoding="utf-8")
    assert load_file(tmp_path / "b.json") == ("k: v\nn[0]: 1\nn[1]: 2", "json")

    assert load_text("<p>甲<script>x</script></p>", "html") == ("甲", "html")
    assert load_text("# 标题\n正文", "markdown") == ("# 标题\n正文", "markdown")

    make_pdf(tmp_path / "c.pdf", LAW)
    assert load_file(tmp_path / "c.pdf") == (LAW + "\n", "pdf")

    (tmp_path / "d.png").write_bytes(b"\x89PNG")
    for unsupported in [lambda: load_file(tmp_path / "d.png"), lambda: load_text("x", "png")]:
        try:
            unsupported()
            assert False, "不支持的格式应报错"
        except UnsupportedFormatError:
            pass


def test_end_to_end(tmp_path):
    if not RUN_REAL_MODEL:
        print("跳过端到端测试：RAG_TEST_REAL_MODEL=0")
        return
    settings = Settings(data_dir=tmp_path / "data")
    pipeline = RAGPipeline(settings)
    assert pipeline.embedder.dim > 0
    print(f"\n模型 {pipeline.embedder.model_name}  设备 {pipeline.embedder.device}  维度 {pipeline.embedder.dim}")

    paths = write_corpus(tmp_path)
    results = {name: pipeline.ingest_file(path) for name, path in paths.items()}

    # 模块 1：每个文件对应一篇文档，清洗后的全文存入 SQLite
    assert pipeline.store.count("documents") == len(TOPICS)
    assert len({r.doc_id for r in results.values()}) == len(TOPICS)
    doc = pipeline.store.get_document(results["law.pdf"].doc_id)
    assert doc["file_type"] == "pdf" and doc["content"] == clean_text(load_file(paths["law.pdf"])[0])

    # 模块 2：分块写入 SQLite 与 Qdrant，数量一致
    total = sum(r.num_chunks for r in results.values())
    assert all(r.num_chunks >= 1 for r in results.values())
    assert pipeline.store.count("chunks") == total == pipeline.vector_store.count()
    print("分块数:", {name: r.num_chunks for name, r in results.items()})
    assert results["astronomy.md"].num_chunks >= 2, "话题从黑洞切换到海洋，应至少切成两块"

    # 图片：PDF 中的图片存入 SQLite（含 PNG 数据与图注），向量写入 Qdrant 的图片集合
    assert results["law.pdf"].num_images == 1
    assert pipeline.store.count("images") == 1 == pipeline.vector_store.count_images()
    image = pipeline.store.get_image(pipeline.store.list_image_ids(results["law.pdf"].doc_id)[0])
    assert image["page"] == 1 and image["caption"] == "图 1 合同示意图"
    assert pipeline.get_image(image["id"])[:8] == b"\x89PNG\r\n\x1a\n"
    found = Retriever(pipeline.vector_store, pipeline.embedder, 10, 0.0).search("合同示意图")
    assert any(r.kind == "image" and r.image_id == image["id"] and r.doc_id == results["law.pdf"].doc_id for r in found)

    # 模块 3：每个问题都命中对应文档，且分数高于阈值、条数不超过 5
    for question, expected_file, keyword in QUESTIONS:
        hits = pipeline.query(question)
        assert 0 < len(hits) <= settings.top_k, question
        assert all(h.score >= settings.retrieval_threshold for h in hits)
        assert hits[0].source == str(paths[expected_file]), (question, hits[0].source)
        assert keyword in hits[0].text, (question, hits[0].text)
        print(f"{question} -> {expected_file}  最高分 {hits[0].score:.3f}")

    # 阈值过滤：与语料无关的问题、以及阈值接近 1 时，都没有结果
    assert pipeline.query("帮我订一张去上海的机票") == []
    assert Retriever(pipeline.vector_store, pipeline.embedder, settings.top_k, 0.999).search("黑洞") == []

    # 重复导入同一文件不产生重复数据
    again = pipeline.ingest_file(paths["astronomy.md"])
    assert again.doc_id == results["astronomy.md"].doc_id
    assert pipeline.store.count("chunks") == total == pipeline.vector_store.count()
    assert pipeline.store.count("images") == 1 == pipeline.vector_store.count_images()

    # 模块 4：重排为占位实现，不改变结果
    hits = pipeline.query("黑洞")
    assert [h.chunk_id for h in Reranker().rerank("黑洞", hits)] == [h.chunk_id for h in hits]
    pipeline.close()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def run_dataset_samples(
    data_dir: Path | None = None, max_pdfs: int | None = None, log_path: Path | None = None
) -> None:
    dataset_dir = BASE_DIR / "dataset" / DATASET_SUBDIR
    pdfs = sorted(dataset_dir.rglob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"{dataset_dir} 下没有 PDF")
    max_pdfs = DATASET_LIMIT if max_pdfs is None else max_pdfs
    if max_pdfs > 0:
        pdfs = pdfs[:max_pdfs]
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    pymupdf.TOOLS.mupdf_display_errors(False)

    settings = Settings.from_env()
    if data_dir is not None:
        settings = replace(settings, data_dir=data_dir)
    log = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("w", encoding="utf-8")

    def emit(message: str = "") -> None:
        print(message)
        if log is not None:
            log.write(message + "\n")
            log.flush()

    pipeline = RAGPipeline(settings)
    emit(f"数据目录 {settings.data_dir}  PDF {len(pdfs)} 个（{dataset_dir.name}）  模型 {pipeline.embedder.model_name}")
    if log_path is not None:
        emit(f"日志文件 {log_path}")
    start, failed, num_chunks = time.time(), 0, 0
    for i, path in enumerate(pdfs, 1):
        try:
            result = pipeline.ingest_file(path)
        except Exception as e:  # noqa: BLE001
            failed += 1
            emit(f"  解析失败 {path.relative_to(dataset_dir)}: {type(e).__name__}: {e}")
            continue
        num_chunks += result.num_chunks
        if i % 50 == 0 or i == len(pdfs):
            emit(f"  已入库 {i}/{len(pdfs)}  累计 {num_chunks} 个分块  耗时 {time.time() - start:.0f}s")
    emit(f"入库完成: {len(pdfs) - failed} 个 PDF, {failed} 个失败, 共 {num_chunks} 个分块, 耗时 {time.time() - start:.0f}s")

    hit_count = 0
    for sample in samples:
        quotes = [s["quote"] for s in sample["sources"]]
        hits = pipeline.query(sample["question"])
        hit = any(_normalize(q) in _normalize(h.text) for q in quotes for h in hits)
        hit_count += hit
        emit(f"\n样本 {sample['id']}  问题: {sample['question']}")
        emit("  [正确结果]")
        for s in sample["sources"]:
            emit(f"    第{s['page']}页 {s['section']}: {s['quote']}")
        emit(f"  [检索结果] {len(hits)} 条  quote {'命中' if hit else '未命中'}")
        for j, h in enumerate(hits, 1):
            text = h.text if len(h.text) <= 800 else h.text[:800] + "..."
            emit(f"    [{j}] 相似度 {h.score:.3f}  {Path(h.source).relative_to(BASE_DIR / 'dataset')}")
            emit(f"        {text}")
    emit(f"\nquote 命中: {hit_count}/{len(samples)}")
    pipeline.close()
    if log is not None:
        log.close()


TOP10_DATA_DIR = BASE_DIR / "data_csai_top10"
TOP10_LOG = BASE_DIR / "logs" / "csai_top10.log"


def reset_data_dir(data_dir: Path) -> None:
    # 入库跳过逻辑按「清洗后全文哈希 + 模型」判断，切分方式改了哈希也不变，
    # 旧分块会被沿用，所以每次运行都清空重建
    if data_dir.exists():
        shutil.rmtree(data_dir)
        print(f"已清空旧数据: {data_dir}")


if __name__ == "__main__":
    if "--dataset" in sys.argv:
        run_dataset_samples()
        sys.exit(0)
    if "--top10" in sys.argv:
        reset_data_dir(TOP10_DATA_DIR)
        run_dataset_samples(data_dir=TOP10_DATA_DIR, max_pdfs=10, log_path=TOP10_LOG)
        sys.exit(0)
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        tmp = Path(tempfile.mkdtemp(prefix="rag-test-"))
        try:
            fn(tmp) if fn.__code__.co_argcount else fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    sys.exit(1 if failed else 0)
