"""存量数据质量测试：只读检查 data/rag.db 与 data/qdrant 中已入库的数据。

直接运行：
    python tests/test_stored_data.py            # 仅检查 SQLite（只读）
    python tests/test_stored_data.py --qdrant   # 额外校验 Qdrant 向量库一致性

保证不修改项目任何已有文件：
- SQLite 以 URI mode=ro 只读打开；
- Qdrant 本地模式打开时必然产生写操作（.lock / meta），因此先整体复制到
  系统临时目录再打开副本，结束后删除副本；
- 建议配合 PYTHONDONTWRITEBYTECODE=1 运行，避免生成 __pycache__。

质量断言阈值参考《A Simple Guide to Retrieval Augmented Generation》第 3.2 节：
分块应保持语义完整，过碎的块（几十字符的半句）会破坏检索与生成质量。
"""

from __future__ import annotations

import shutil
import sqlite3
import statistics
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "rag.db"
QDRANT_DIR = BASE_DIR / "data" / "qdrant"

RUN_QDRANT = "--qdrant" in sys.argv
if RUN_QDRANT:
    sys.argv.remove("--qdrant")

# ---- 质量期望（可按项目阶段调整） ----------------------------------------
MIN_MEDIAN_LEN = 100        # 块长度中位数下限（字符）
MAX_TINY_RATIO = 0.10       # <50 字符的碎块占比上限
MAX_NEWLINE_RATIO = 0.01    # 块内残留换行符占比上限（旧版分块器的痕迹）
MAX_LOWER_START_RATIO = 0.20  # 英文小写字母开头的块占比上限（半句截断的信号）
QDRANT_SAMPLE = 300         # 向量库抽样校验条数


def _connect_ro() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _fetch_chunks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT id, doc_id, chunk_index, text, embedding_model FROM chunks"
    ).fetchall()


class TestStoredData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DB_PATH.is_file():
            raise unittest.SkipTest(f"数据库不存在: {DB_PATH}")
        cls.conn = _connect_ro()
        cls.chunks = _fetch_chunks(cls.conn)
        cls.docs = cls.conn.execute("SELECT id, title FROM documents").fetchall()

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    # ---- 1. 结构完整性 ----------------------------------------------------
    def test_01_structure(self):
        doc_ids = {d["id"] for d in self.docs}
        orphans = [c["id"] for c in self.chunks if c["doc_id"] not in doc_ids]
        dup_keys = [
            k for k, n in Counter((c["doc_id"], c["chunk_index"]) for c in self.chunks).items()
            if n > 1
        ]
        empty_docs = sorted(doc_ids - {c["doc_id"] for c in self.chunks})
        models = Counter(c["embedding_model"] for c in self.chunks)
        print(f"\n[结构] 文档 {len(doc_ids)} 篇, 分块 {len(self.chunks)} 条, 模型 {dict(models)}")
        print(f"[结构] 孤儿块 {len(orphans)}, 重复(doc_id,chunk_index) {len(dup_keys)}, 无块文档 {empty_docs}")
        self.assertEqual(orphans, [], "存在孤儿块（doc_id 无对应文档）")
        self.assertEqual(dup_keys, [], "存在重复的 (doc_id, chunk_index)")
        self.assertEqual(empty_docs, [], "存在没有任何分块的文档")
        self.assertEqual(len(models), 1, "同一库中混用了多个嵌入模型")

    def test_02_chunk_index_continuity(self):
        by_doc: dict[int, list[int]] = {}
        for c in self.chunks:
            by_doc.setdefault(c["doc_id"], []).append(c["chunk_index"])
        broken = [
            doc_id for doc_id, idx in by_doc.items()
            if sorted(idx) != list(range(len(idx)))
        ]
        print(f"[结构] chunk_index 不连续/不从0开始的文档: {broken[:10]}{' ...' if len(broken) > 10 else ''}")
        self.assertEqual(broken, [], "存在 chunk_index 断裂的文档（入库/删除逻辑可能不一致）")

    # ---- 2. 分块质量 ------------------------------------------------------
    def test_03_length_distribution(self):
        lens = [len(c["text"]) for c in self.chunks]
        buckets = Counter()
        for L in lens:
            buckets["<50" if L < 50 else "50-150" if L < 150 else "150-500" if L < 500
                    else "500-1500" if L < 1500 else ">=1500"] += 1
        median = statistics.median(lens)
        tiny_ratio = buckets["<50"] / len(lens)
        print(f"\n[长度] min={min(lens)} median={median} mean={statistics.mean(lens):.1f} max={max(lens)}")
        print(f"[长度] 分布: {dict(buckets)}")
        print(f"[长度] <50字符碎块占比 {tiny_ratio:.1%}（期望 <{MAX_TINY_RATIO:.0%}）")
        self.assertGreaterEqual(median, MIN_MEDIAN_LEN,
                                f"块长度中位数 {median} < {MIN_MEDIAN_LEN}，整体过碎")
        self.assertLess(tiny_ratio, MAX_TINY_RATIO,
                        f"碎块占比 {tiny_ratio:.1%} 超限，语义分块阈值/句子切分需要修正")

    def test_04_stale_newline_fragments(self):
        with_nl = [c for c in self.chunks if "\n" in c["text"]]
        ratio = len(with_nl) / len(self.chunks)
        print(f"\n[旧索引] 块内含换行符 {len(with_nl)} 条 ({ratio:.1%})")
        for c in with_nl[:3]:
            print(f"  例: doc#{c['doc_id']} chunk#{c['chunk_index']} {c['text'][:60]!r}")
        # 当前 split_sentences 会把 \n 替换为空格：块内出现 \n 说明数据由旧版代码生成
        self.assertLess(ratio, MAX_NEWLINE_RATIO,
                        "大量块内残留换行符：库中是旧版分块器的产物，需重建索引")

    def test_05_mid_sentence_fragments(self):
        lower_start = sum(
            1 for c in self.chunks
            if c["text"] and c["text"][0].isascii() and c["text"][0].islower()
        )
        hyphen_end = sum(1 for c in self.chunks if c["text"].rstrip().endswith("-"))
        ratio = lower_start / len(self.chunks)
        print(f"\n[半句] 小写字母开头 {lower_start} 条 ({ratio:.1%}), 连字符截断结尾 {hyphen_end} 条")
        self.assertLess(ratio, MAX_LOWER_START_RATIO,
                        "大量块从半句开始：PDF 断行/连字符未在分块前正确合并")

    # ---- 3. Qdrant 一致性（副本上执行） -----------------------------------
    @unittest.skipUnless(RUN_QDRANT, "未指定 --qdrant")
    def test_06_qdrant_consistency(self):
        from qdrant_client import QdrantClient

        tmp = tempfile.mkdtemp(prefix="rag_qdrant_check_")
        try:
            copy_dir = Path(tmp) / "qdrant"
            shutil.copytree(QDRANT_DIR, copy_dir)
            client = QdrantClient(path=str(copy_dir))
            try:
                names = [c.name for c in client.get_collections().collections]
                print(f"\n[Qdrant] collections: {names}")
                self.assertEqual(len(names), 1, "应只有一个 collection")
                name = names[0]
                vec_count = client.count(name, exact=True).count
                print(f"[Qdrant] 向量 {vec_count} 条 vs SQLite 分块 {len(self.chunks)} 条")
                self.assertEqual(vec_count, len(self.chunks), "向量数与 SQLite 分块数不一致")

                import random
                random.seed(42)
                sample = random.sample(self.chunks, min(QDRANT_SAMPLE, len(self.chunks)))
                points = client.retrieve(name, ids=[c["id"] for c in sample], with_payload=True)
                found = {p.id: p for p in points}
                missing, text_mismatch, doc_mismatch = [], [], []
                for c in sample:
                    p = found.get(c["id"])
                    if p is None:
                        missing.append(c["id"])
                        continue
                    if p.payload.get("text") != c["text"]:
                        text_mismatch.append(c["id"])
                    if p.payload.get("doc_id") != c["doc_id"]:
                        doc_mismatch.append(c["id"])
                print(f"[Qdrant] 抽样 {len(sample)}: 缺失 {len(missing)}, "
                      f"文本不一致 {len(text_mismatch)}, doc_id 不一致 {len(doc_mismatch)}")
                self.assertEqual(missing, [], "SQLite 中的块在向量库缺失")
                self.assertEqual(text_mismatch, [], "两侧文本不一致（重建索引未同步）")
                self.assertEqual(doc_mismatch, [], "两侧 doc_id 不一致")
            finally:
                client.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print(f"数据库: {DB_PATH}")
    unittest.main(verbosity=2)