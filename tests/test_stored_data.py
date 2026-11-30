"""Stored-data quality test: read-only inspection of the data already ingested in data/rag.db and data/qdrant.

Run directly:
    python tests/test_stored_data.py            # SQLite only (read-only)
    python tests/test_stored_data.py --qdrant   # additionally verify consistency with the Qdrant vector store

Guaranteed not to modify any existing project file:
- SQLite is opened read-only via URI mode=ro;
- opening Qdrant in local mode always writes (.lock / meta), so the directory is first copied as a whole to the
  system temp directory and the copy is opened, then deleted;
- running with PYTHONDONTWRITEBYTECODE=1 is recommended to avoid generating __pycache__.

Quality thresholds follow Section 3.2 of "A Simple Guide to Retrieval Augmented Generation":
chunks should stay semantically complete; overly fragmented chunks (a few dozen characters of half a sentence)
degrade retrieval and generation quality.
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

# ---- Quality expectations (adjust per project stage) ----------------------------------------
MIN_MEDIAN_LEN = 100        # lower bound on the median chunk length (chars)
MAX_TINY_RATIO = 0.10       # upper bound on the share of fragments shorter than 50 chars
MAX_NEWLINE_RATIO = 0.01    # upper bound on the share of chunks with leftover newlines (a trace of the old chunker)
MAX_LOWER_START_RATIO = 0.20  # upper bound on the share of chunks starting with a lowercase ASCII letter (signal of mid-sentence truncation)
QDRANT_SAMPLE = 300         # number of vectors sampled for the vector-store check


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
            raise unittest.SkipTest(f"Database not found: {DB_PATH}")
        cls.conn = _connect_ro()
        cls.chunks = _fetch_chunks(cls.conn)
        cls.docs = cls.conn.execute("SELECT id, title FROM documents").fetchall()

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    # ---- 1. Structural integrity ----------------------------------------------------
    def test_01_structure(self):
        doc_ids = {d["id"] for d in self.docs}
        orphans = [c["id"] for c in self.chunks if c["doc_id"] not in doc_ids]
        dup_keys = [
            k for k, n in Counter((c["doc_id"], c["chunk_index"]) for c in self.chunks).items()
            if n > 1
        ]
        empty_docs = sorted(doc_ids - {c["doc_id"] for c in self.chunks})
        models = Counter(c["embedding_model"] for c in self.chunks)
        print(f"\n[structure] documents {len(doc_ids)}, chunks {len(self.chunks)}, models {dict(models)}")
        print(f"[structure] orphan chunks {len(orphans)}, duplicate (doc_id,chunk_index) {len(dup_keys)}, documents without chunks {empty_docs}")
        self.assertEqual(orphans, [], "Orphan chunks exist (doc_id without a matching document)")
        self.assertEqual(dup_keys, [], "Duplicate (doc_id, chunk_index) exist")
        self.assertEqual(empty_docs, [], "Documents without any chunk exist")
        self.assertEqual(len(models), 1, "Multiple embedding models are mixed in one database")

    def test_02_chunk_index_continuity(self):
        by_doc: dict[int, list[int]] = {}
        for c in self.chunks:
            by_doc.setdefault(c["doc_id"], []).append(c["chunk_index"])
        broken = [
            doc_id for doc_id, idx in by_doc.items()
            if sorted(idx) != list(range(len(idx)))
        ]
        print(f"[structure] documents with non-contiguous / non-zero-based chunk_index: {broken[:10]}{' ...' if len(broken) > 10 else ''}")
        self.assertEqual(broken, [], "Documents with broken chunk_index exist (ingest/delete logic may be inconsistent)")

    # ---- 2. Chunk quality ------------------------------------------------------
    def test_03_length_distribution(self):
        lens = [len(c["text"]) for c in self.chunks]
        buckets = Counter()
        for L in lens:
            buckets["<50" if L < 50 else "50-150" if L < 150 else "150-500" if L < 500
                    else "500-1500" if L < 1500 else ">=1500"] += 1
        median = statistics.median(lens)
        tiny_ratio = buckets["<50"] / len(lens)
        print(f"\n[length] min={min(lens)} median={median} mean={statistics.mean(lens):.1f} max={max(lens)}")
        print(f"[length] distribution: {dict(buckets)}")
        print(f"[length] share of fragments under 50 chars {tiny_ratio:.1%} (expected <{MAX_TINY_RATIO:.0%})")
        self.assertGreaterEqual(median, MIN_MEDIAN_LEN,
                                f"Median chunk length {median} < {MIN_MEDIAN_LEN}: chunks are too fragmented overall")
        self.assertLess(tiny_ratio, MAX_TINY_RATIO,
                        f"Fragment share {tiny_ratio:.1%} exceeds the limit; the semantic chunk threshold / sentence splitting needs fixing")

    def test_04_stale_newline_fragments(self):
        with_nl = [c for c in self.chunks if "\n" in c["text"]]
        ratio = len(with_nl) / len(self.chunks)
        print(f"\n[old index] chunks containing newlines {len(with_nl)} ({ratio:.1%})")
        for c in with_nl[:3]:
            print(f"  e.g. doc#{c['doc_id']} chunk#{c['chunk_index']} {c['text'][:60]!r}")
        # The current split_sentences replaces \n with spaces: a \n inside a chunk means the data was produced by the old chunker
        self.assertLess(ratio, MAX_NEWLINE_RATIO,
                        "Many chunks still contain newlines: the database is a product of the old chunker and the index must be rebuilt")

    def test_05_mid_sentence_fragments(self):
        lower_start = sum(
            1 for c in self.chunks
            if c["text"] and c["text"][0].isascii() and c["text"][0].islower()
        )
        hyphen_end = sum(1 for c in self.chunks if c["text"].rstrip().endswith("-"))
        ratio = lower_start / len(self.chunks)
        print(f"\n[half sentence] lowercase starts {lower_start} ({ratio:.1%}), hyphen-truncated ends {hyphen_end}")
        self.assertLess(ratio, MAX_LOWER_START_RATIO,
                        "Many chunks start mid-sentence: PDF line breaks / hyphens were not merged properly before chunking")

    # ---- 3. Qdrant consistency (run on a copy) -----------------------------------
    @unittest.skipUnless(RUN_QDRANT, "--qdrant not given")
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
                self.assertEqual(len(names), 1, "There should be exactly one collection")
                name = names[0]
                vec_count = client.count(name, exact=True).count
                print(f"[Qdrant] vectors {vec_count} vs SQLite chunks {len(self.chunks)}")
                self.assertEqual(vec_count, len(self.chunks), "Vector count does not match the SQLite chunk count")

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
                print(f"[Qdrant] sample {len(sample)}: missing {len(missing)}, "
                      f"text mismatch {len(text_mismatch)}, doc_id mismatch {len(doc_mismatch)}")
                self.assertEqual(missing, [], "Chunks in SQLite are missing from the vector store")
                self.assertEqual(text_mismatch, [], "Text differs between the two sides (index rebuild out of sync)")
                self.assertEqual(doc_mismatch, [], "doc_id differs between the two sides")
            finally:
                client.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print(f"Database: {DB_PATH}")
    unittest.main(verbosity=2)
