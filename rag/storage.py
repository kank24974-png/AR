from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                file_type TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding_model TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page INTEGER NOT NULL,
                caption TEXT NOT NULL,
                data BLOB NOT NULL,
                embedding_model TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_images_doc ON images(doc_id);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def find_document_by_hash(self, content_hash: str) -> sqlite3.Row | None:
        cur = self._conn.execute("SELECT * FROM documents WHERE content_hash = ?", (content_hash,))
        return cur.fetchone()

    def get_document(self, doc_id: int) -> sqlite3.Row | None:
        cur = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
        return cur.fetchone()

    def find_documents_by_source(self, source: str) -> list[sqlite3.Row]:
        cur = self._conn.execute("SELECT * FROM documents WHERE source = ? ORDER BY id", (source,))
        return cur.fetchall()

    def list_documents(self) -> list[sqlite3.Row]:
        cur = self._conn.execute(
            "SELECT d.id, d.source, d.title, d.file_type, d.created_at,"
            " (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS num_chunks,"
            " (SELECT COUNT(*) FROM images i WHERE i.doc_id = d.id) AS num_images"
            " FROM documents d ORDER BY d.id"
        )
        return cur.fetchall()

    def delete_document(self, doc_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM images WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def insert_document(
        self, source: str, title: str, file_type: str, content: str, content_hash: str
    ) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO documents (source, title, file_type, content, content_hash, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (source, title, file_type, content, content_hash, _now()),
            )
        return int(cur.lastrowid)

    def update_document(self, doc_id: int, source: str, title: str, file_type: str, content: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE documents SET source = ?, title = ?, file_type = ?, content = ? WHERE id = ?",
                (source, title, file_type, content, doc_id),
            )

    def list_chunk_ids(self, doc_id: int) -> list[int]:
        cur = self._conn.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))
        return [int(row["id"]) for row in cur.fetchall()]

    def list_chunks(self, doc_id: int) -> list[sqlite3.Row]:
        cur = self._conn.execute(
            "SELECT id, chunk_index, text FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)
        )
        return cur.fetchall()

    def chunk_models(self, doc_id: int) -> set[str]:
        cur = self._conn.execute("SELECT DISTINCT embedding_model FROM chunks WHERE doc_id = ?", (doc_id,))
        return {row["embedding_model"] for row in cur.fetchall()}

    def delete_chunks(self, doc_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def insert_chunks(self, doc_id: int, texts: list[str], embedding_model: str) -> list[int]:
        if not texts:
            return []
        with self._conn:
            self._conn.executemany(
                "INSERT INTO chunks (doc_id, chunk_index, text, embedding_model) VALUES (?, ?, ?, ?)",
                [(doc_id, i, text, embedding_model) for i, text in enumerate(texts)],
            )
        cur = self._conn.execute(
            "SELECT id FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)
        )
        return [int(row["id"]) for row in cur.fetchall()]

    def count(self, table: str) -> int:
        if table not in ("documents", "chunks", "images"):
            raise ValueError(table)
        return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def list_image_ids(self, doc_id: int) -> list[int]:
        cur = self._conn.execute("SELECT id FROM images WHERE doc_id = ?", (doc_id,))
        return [int(row["id"]) for row in cur.fetchall()]

    def image_models(self, doc_id: int) -> set[str]:
        cur = self._conn.execute("SELECT DISTINCT embedding_model FROM images WHERE doc_id = ?", (doc_id,))
        return {row["embedding_model"] for row in cur.fetchall()}

    def delete_images(self, doc_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM images WHERE doc_id = ?", (doc_id,))

    def insert_images(self, doc_id: int, images: list[tuple[int, str, bytes]], embedding_model: str) -> list[int]:
        if not images:
            return []
        with self._conn:
            self._conn.executemany(
                "INSERT INTO images (doc_id, page, caption, data, embedding_model) VALUES (?, ?, ?, ?, ?)",
                [(doc_id, page, caption, data, embedding_model) for page, caption, data in images],
            )
        cur = self._conn.execute("SELECT id FROM images WHERE doc_id = ? ORDER BY id", (doc_id,))
        return [int(row["id"]) for row in cur.fetchall()]

    def get_image(self, image_id: int) -> sqlite3.Row | None:
        cur = self._conn.execute("SELECT * FROM images WHERE id = ?", (image_id,))
        return cur.fetchone()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
