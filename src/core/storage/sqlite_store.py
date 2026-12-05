# -*- coding: utf-8 -*-
"""通用 SQLite 存储层（documents / chunks / sessions / messages / traces）。"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteStore:
    """管理通用文档状态、Parent-Child 分块元数据、多轮会话和链路追踪日志。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                file_name TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                domain TEXT NOT NULL DEFAULT 'general',
                total_pages INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'indexed',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
            CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_path);

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                parent_id TEXT,
                chunk_type TEXT NOT NULL,      -- 'parent' | 'child' | 'table'
                page_num INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                is_searchable INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_searchable ON chunks(is_searchable);

            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                domain TEXT NOT NULL DEFAULT 'general',
                summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);

            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                session_id TEXT,
                question TEXT NOT NULL,
                rewritten_query TEXT,
                tool_steps_json TEXT NOT NULL DEFAULT '[]',
                total_latency_ms REAL NOT NULL DEFAULT 0.0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ok',
                error_message TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return self._row_to_doc(row) if row else None

    def get_document_by_sha256(self, sha256: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return self._row_to_doc(row) if row else None

    def get_document_by_source(self, source_path: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE source_path = ?", (source_path,)
        ).fetchone()
        return self._row_to_doc(row) if row else None

    def upsert_document(
        self,
        *,
        doc_id: str,
        source_path: str,
        file_name: str,
        sha256: str,
        domain: str,
        total_pages: int,
        chunk_count: int,
        metadata: Dict[str, Any],
        status: str = "indexed",
    ) -> None:
        now = _utc_now()
        existing = self.get_document_by_id(doc_id)
        created_at = existing["created_at"] if existing else now
        self._conn.execute(
            """
            INSERT INTO documents (
                doc_id, source_path, file_name, sha256, domain,
                total_pages, chunk_count, metadata_json, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                source_path = excluded.source_path,
                file_name = excluded.file_name,
                sha256 = excluded.sha256,
                domain = excluded.domain,
                total_pages = excluded.total_pages,
                chunk_count = excluded.chunk_count,
                metadata_json = excluded.metadata_json,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                doc_id,
                source_path,
                file_name,
                sha256,
                domain,
                total_pages,
                chunk_count,
                json.dumps(metadata, ensure_ascii=False),
                status,
                created_at,
                now,
            ),
        )
        self._conn.commit()

    def delete_document_chunks(self, doc_id: str) -> int:
        cur = self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        return cur.rowcount

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        now = _utc_now()
        rows = [
            (
                c["chunk_id"],
                c["doc_id"],
                c.get("parent_id"),
                c["chunk_type"],
                c["page_num"],
                c["chunk_index"],
                c["text"],
                json.dumps(c.get("metadata", {}), ensure_ascii=False),
                1 if c.get("is_searchable", True) else 0,
                now,
            )
            for c in chunks
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO chunks (
                chunk_id, doc_id, parent_id, chunk_type, page_num,
                chunk_index, text, metadata_json, is_searchable, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def get_searchable_chunks(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE is_searchable = 1 ORDER BY doc_id, page_num, chunk_index"
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return self._row_to_chunk(row) if row else None

    def get_stats(self) -> Dict[str, Any]:
        doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        rows = self._conn.execute(
            "SELECT chunk_type, COUNT(*) AS cnt FROM chunks GROUP BY chunk_type"
        ).fetchall()
        by_type = {r["chunk_type"]: r["cnt"] for r in rows}
        searchable_count = self._conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE is_searchable = 1"
        ).fetchone()[0]
        return {
            "documents": doc_count,
            "chunks_by_type": by_type,
            "searchable_chunks": searchable_count,
            "total_chunks": sum(by_type.values()),
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY updated_at DESC"
        ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    # ---------- 会话与多轮消息 ----------
    def ensure_session(
        self, session_id: str, title: str = "", domain: str = "general"
    ) -> Dict[str, Any]:
        existing = self.get_session(session_id)
        if existing:
            return existing
        now = _utc_now()
        self._conn.execute(
            """
            INSERT INTO sessions (session_id, title, domain, summary, created_at, updated_at)
            VALUES (?, ?, ?, '', ?, ?)
            """,
            (session_id, title[:120], domain, now, now),
        )
        self._conn.commit()
        return self.get_session(session_id)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def update_session_summary(self, session_id: str, summary: str) -> None:
        self._conn.execute(
            "UPDATE sessions SET summary = ?, updated_at = ? WHERE session_id = ?",
            (summary, _utc_now(), session_id),
        )
        self._conn.commit()

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        now = _utc_now()
        cur = self._conn.execute(
            """
            INSERT INTO messages (
                session_id, role, content, tool_calls_json, sources_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                json.dumps(tool_calls or [], ensure_ascii=False),
                json.dumps(sources or [], ensure_ascii=False),
                now,
            ),
        )
        self._conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (now, session_id),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def get_messages(
        self, session_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if limit is not None and limit > 0:
            rows = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE session_id = ?
                    ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["tool_calls"] = json.loads(d.pop("tool_calls_json", "[]") or "[]")
            d["sources"] = json.loads(d.pop("sources_json", "[]") or "[]")
            results.append(d)
        return results

    # ---------- Trace 可观测性日志 ----------
    def save_trace(
        self,
        *,
        trace_id: str,
        session_id: Optional[str],
        question: str,
        rewritten_query: Optional[str],
        tool_steps: List[Dict[str, Any]],
        total_latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        status: str = "ok",
        error_message: Optional[str] = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO traces (
                trace_id, session_id, question, rewritten_query, tool_steps_json,
                total_latency_ms, prompt_tokens, completion_tokens, total_tokens,
                status, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                session_id,
                question,
                rewritten_query,
                json.dumps(tool_steps, ensure_ascii=False),
                round(float(total_latency_ms), 2),
                int(prompt_tokens),
                int(completion_tokens),
                int(total_tokens),
                status,
                error_message,
                _utc_now(),
            ),
        )
        self._conn.commit()

    def list_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["tool_steps"] = json.loads(d.pop("tool_steps_json", "[]") or "[]")
            results.append(d)
        return results

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        return d

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        d["is_searchable"] = bool(d["is_searchable"])
        return d
