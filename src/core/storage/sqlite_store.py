# -*- coding: utf-8 -*-
"""通用 SQLite 存储层（线程安全 RLock、WAL 模式、批量查询、Trace TTFT 与异步入库任务表）。"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteStore:
    """管理通用文档状态、Parent-Child 分块元数据、多轮会话、异步入库任务与链路追踪日志。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA busy_timeout=15000;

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
                CREATE INDEX IF NOT EXISTS idx_documents_domain ON documents(domain);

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
                    summary_msg_count INTEGER NOT NULL DEFAULT 0,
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
                    ttft_ms REAL NOT NULL DEFAULT 0.0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ok',
                    error_message TEXT,
                    grounding_json TEXT NOT NULL DEFAULT '{}',
                    spans_json TEXT NOT NULL DEFAULT '[]',
                    domain TEXT,
                    answer TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    job_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    result_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workspace_memories (
                    memory_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL DEFAULT 'general',
                    category TEXT NOT NULL DEFAULT 'fact',
                    content TEXT NOT NULL,
                    source_session_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_domain ON workspace_memories(domain);
                """
            )
            # 平滑迁移老库：补齐新增列（若已存在则忽略）
            self._ensure_column("traces", "ttft_ms", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(
                "traces", "grounding_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column("traces", "spans_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column("traces", "domain", "TEXT")
            self._ensure_column("traces", "answer", "TEXT")
            self._ensure_column(
                "sessions", "summary_msg_count", "INTEGER NOT NULL DEFAULT 0"
            )
            self._conn.commit()

    def _ensure_column(self, table: str, column: str, col_def: str) -> None:
        cols = {
            row["name"]
            for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document_by_sha256(
        self, sha256: str, domain: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if domain:
                row = self._conn.execute(
                    "SELECT * FROM documents WHERE sha256 = ? AND domain = ?",
                    (sha256, domain),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
                ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document_by_source(
        self, source_path: str, domain: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if domain:
                row = self._conn.execute(
                    "SELECT * FROM documents WHERE source_path = ? AND domain = ?",
                    (source_path, domain),
                ).fetchone()
            else:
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
        with self._lock:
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

    def update_document_status(self, doc_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE doc_id = ?",
                (status, _utc_now(), doc_id),
            )
            self._conn.commit()

    def delete_document_chunks(self, doc_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount

    def delete_document(self, doc_id: str) -> bool:
        """原子删除文档及其全部 chunks（领域业务表与 Qdrant 向量由调用方配合清理）。"""
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        with self._lock:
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
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.* FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.is_searchable = 1 AND d.status = 'indexed'
                ORDER BY c.doc_id, c.page_num, c.chunk_index
                """
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def get_searchable_chunks_by_doc(
        self, doc_id: str, *, only_indexed: bool = True
    ) -> List[Dict[str, Any]]:
        with self._lock:
            if only_indexed:
                rows = self._conn.execute(
                    """
                    SELECT c.* FROM chunks c
                    INNER JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.doc_id = ? AND c.is_searchable = 1 AND d.status = 'indexed'
                    ORDER BY c.page_num, c.chunk_index
                    """,
                    (doc_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM chunks
                    WHERE doc_id = ? AND is_searchable = 1
                    ORDER BY page_num, chunk_index
                    """,
                    (doc_id,),
                ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def get_page_chunks(
        self, doc_id: str, start_page: int, end_page: int
    ) -> List[Dict[str, Any]]:
        """按页码区间回查某文档的完整正文父块与表格块（若某页无 parent 则自动回退 child，防重复防漏）。"""
        s_page = max(1, int(start_page))
        e_page = max(s_page, int(end_page))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.* FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.doc_id = ? AND d.status = 'indexed'
                  AND c.page_num >= ? AND c.page_num <= ?
                ORDER BY c.page_num ASC, c.chunk_index ASC
                """,
                (doc_id, s_page, e_page),
            ).fetchall()
            all_chunks = [self._row_to_chunk(r) for r in rows]

        by_page: Dict[int, List[Dict[str, Any]]] = {}
        for ch in all_chunks:
            by_page.setdefault(int(ch["page_num"]), []).append(ch)

        selected: List[Dict[str, Any]] = []
        for pnum in sorted(by_page.keys()):
            page_list = by_page[pnum]
            has_parent = any(c["chunk_type"] == "parent" for c in page_list)
            for c in page_list:
                if c["chunk_type"] == "table":
                    selected.append(c)
                elif has_parent and c["chunk_type"] == "parent":
                    selected.append(c)
                elif not has_parent and c["chunk_type"] == "child":
                    selected.append(c)
        return selected

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            return self._row_to_chunk(row) if row else None

    def get_chunks_by_ids(
        self, chunk_ids: Sequence[str]
    ) -> Dict[str, Dict[str, Any]]:
        """批量按 chunk_id 回查分块，消除混合检索阶段逐条查库的 N+1 问题。"""
        unique_ids = list(dict.fromkeys(cid for cid in chunk_ids if cid))
        if not unique_ids:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        batch_size = 400
        with self._lock:
            for start in range(0, len(unique_ids), batch_size):
                sub = unique_ids[start : start + batch_size]
                placeholders = ",".join("?" for _ in sub)
                rows = self._conn.execute(
                    f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                    sub,
                ).fetchall()
                for r in rows:
                    d = self._row_to_chunk(r)
                    result[d["chunk_id"]] = d
        return result

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            doc_count = self._conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'indexed'"
            ).fetchone()[0]
            rows = self._conn.execute(
                """
                SELECT c.chunk_type, COUNT(*) AS cnt
                FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE d.status = 'indexed'
                GROUP BY c.chunk_type
                """
            ).fetchall()
            by_type = {r["chunk_type"]: r["cnt"] for r in rows}
            searchable_count = self._conn.execute(
                """
                SELECT COUNT(*)
                FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.is_searchable = 1 AND d.status = 'indexed'
                """
            ).fetchone()[0]
            return {
                "documents": doc_count,
                "chunks_by_type": by_type,
                "searchable_chunks": searchable_count,
                "total_chunks": sum(by_type.values()),
            }

    def list_documents(
        self,
        *,
        only_indexed: bool = False,
        domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            clauses: List[str] = []
            params: List[Any] = []
            if only_indexed:
                clauses.append("status = 'indexed'")
            if domain:
                clauses.append("domain = ?")
                params.append(domain)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"SELECT * FROM documents {where_sql} ORDER BY updated_at DESC",
                params,
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    # ---------- 异步入库任务状态追踪 ----------
    def create_ingest_job(self, job_id: str, file_name: str, domain: str) -> Dict[str, Any]:
        with self._lock:
            now = _utc_now()
            self._conn.execute(
                """
                INSERT INTO ingest_jobs (job_id, file_name, domain, status, created_at, updated_at)
                VALUES (?, ?, ?, 'queued', ?, ?)
                """,
                (job_id, file_name, domain, now, now),
            )
            self._conn.commit()
            return self.get_ingest_job(job_id)  # type: ignore[return-value]

    def update_ingest_job(
        self,
        job_id: str,
        *,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE ingest_jobs
                SET status = ?, result_json = ?, error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    json.dumps(result, ensure_ascii=False) if result is not None else None,
                    error_message,
                    _utc_now(),
                    job_id,
                ),
            )
            self._conn.commit()

    def get_ingest_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            raw_res = d.pop("result_json", None)
            d["result"] = json.loads(raw_res) if raw_res else None
            return d

    def list_ingest_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ingest_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                raw_res = d.pop("result_json", None)
                d["result"] = json.loads(raw_res) if raw_res else None
                out.append(d)
            return out

    # ---------- 会话与多轮消息 ----------
    def ensure_session(
        self, session_id: str, title: str = "", domain: str = "general"
    ) -> Dict[str, Any]:
        target_domain = (domain or "").strip().lower() or "general"
        with self._lock:
            existing = self.get_session(session_id)
            if existing:
                # 会话与工作区强绑定：同一 session_id 禁止跨域复用，避免历史上下文串域
                existing_domain = (existing.get("domain") or "").strip().lower() or "general"
                if existing_domain != target_domain:
                    raise ValueError(
                        f"会话 '{session_id}' 属于工作区 '{existing_domain}'，"
                        f"禁止在 '{target_domain}' 跨区访问"
                    )
                return existing
            now = _utc_now()
            try:
                self._conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, title, domain, summary, summary_msg_count, created_at, updated_at
                    ) VALUES (?, ?, ?, '', 0, ?, ?)
                    """,
                    (session_id, title[:120], target_domain, now, now),
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                self._conn.rollback()
                existing_after = self.get_session(session_id)
                if existing_after is not None:
                    existing_domain = (existing_after.get("domain") or "").strip().lower() or "general"
                    if existing_domain != target_domain:
                        raise ValueError(
                            f"会话 '{session_id}' 属于工作区 '{existing_domain}'，"
                            f"禁止在 '{target_domain}' 跨区访问"
                        )
                    return existing_after
                raise
            return self.get_session(session_id)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_sessions(
        self, limit: int = 50, domain: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self._lock:
            if domain:
                rows = self._conn.execute(
                    "SELECT * FROM sessions WHERE domain = ? ORDER BY updated_at DESC LIMIT ?",
                    (domain, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def update_session_summary(
        self, session_id: str, summary: str, summarized_msg_count: Optional[int] = None
    ) -> None:
        with self._lock:
            if summarized_msg_count is not None:
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET summary = ?, summary_msg_count = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (summary, int(summarized_msg_count), _utc_now(), session_id),
                )
            else:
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
        with self._lock:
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
        with self._lock:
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

    # ---------- 跨会话工作区记忆 ----------
    def save_memory(
        self,
        domain: str,
        content: str,
        category: str = "fact",
        source_session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """写入或更新一条工作区记忆（同 memory_id 覆盖并刷新 updated_at）。"""
        text = (content or "").strip()
        if not text:
            raise ValueError("content 不能为空")
        mid = (memory_id or "").strip() or uuid.uuid4().hex
        dom = (domain or "").strip() or "general"
        cat = (category or "").strip() or "fact"
        with self._lock:
            existing = self._conn.execute(
                "SELECT created_at FROM workspace_memories WHERE memory_id = ?",
                (mid,),
            ).fetchone()
            now = _utc_now()
            created_at = existing["created_at"] if existing else now
            self._conn.execute(
                """
                INSERT INTO workspace_memories (
                    memory_id, domain, category, content, source_session_id,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    domain = excluded.domain,
                    category = excluded.category,
                    content = excluded.content,
                    source_session_id = excluded.source_session_id,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    mid,
                    dom,
                    cat,
                    text,
                    source_session_id,
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                    created_at,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM workspace_memories WHERE memory_id = ?", (mid,)
            ).fetchone()
            return self._row_to_memory(row)  # type: ignore[arg-type]

    def list_memories(self, domain: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM workspace_memories
                WHERE domain = ? ORDER BY updated_at DESC LIMIT ?
                """,
                ((domain or "").strip() or "general", max(1, int(limit))),
            ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def search_memories(
        self, domain: str, query: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """域内大小写不敏感子串检索，命中位置靠前者优先，绝不跨 domain 返回。"""
        text = (query or "").strip()
        if not text:
            return self.list_memories(domain, limit)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM workspace_memories
                WHERE domain = ? AND INSTR(LOWER(content), LOWER(?)) > 0
                ORDER BY INSTR(LOWER(content), LOWER(?)) ASC, updated_at DESC
                LIMIT ?
                """,
                (
                    (domain or "").strip() or "general",
                    text,
                    text,
                    max(1, int(limit)),
                ),
            ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def delete_memory(self, memory_id: str, domain: Optional[str] = None) -> bool:
        """删除记忆；传 domain 时只允许删本域数据，他域一律未命中。"""
        target = (domain or "").strip()
        with self._lock:
            if target:
                cur = self._conn.execute(
                    "DELETE FROM workspace_memories WHERE memory_id = ? AND domain = ?",
                    (memory_id, target),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM workspace_memories WHERE memory_id = ?", (memory_id,)
                )
            self._conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        try:
            parsed = json.loads(d.pop("metadata_json", "{}") or "{}")
        except (TypeError, ValueError):
            parsed = {}
        d["metadata"] = parsed if isinstance(parsed, dict) else {}
        return d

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
        ttft_ms: float = 0.0,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        status: str = "ok",
        error_message: Optional[str] = None,
        grounding: Optional[Dict[str, Any]] = None,
        spans: Optional[List[Dict[str, Any]]] = None,
        domain: Optional[str] = None,
        answer: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    trace_id, session_id, question, rewritten_query, tool_steps_json,
                    total_latency_ms, ttft_ms, prompt_tokens, completion_tokens, total_tokens,
                    status, error_message, grounding_json, spans_json, domain, answer, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    session_id,
                    question,
                    rewritten_query,
                    json.dumps(tool_steps, ensure_ascii=False),
                    round(float(total_latency_ms), 2),
                    round(float(ttft_ms), 2),
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(total_tokens),
                    status,
                    error_message,
                    json.dumps(grounding or {}, ensure_ascii=False),
                    json.dumps(spans or [], ensure_ascii=False),
                    domain,
                    answer,
                    _utc_now(),
                ),
            )
            self._conn.commit()

    def list_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            results: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["tool_steps"] = json.loads(d.pop("tool_steps_json", "[]") or "[]")
                d["grounding"] = json.loads(d.pop("grounding_json", "{}") or "{}")
                d["spans"] = self._load_spans(d.pop("spans_json", None))
                results.append(d)
            return results

    @staticmethod
    def _load_spans(raw: Optional[str]) -> List[Dict[str, Any]]:
        """老库缺列 / 坏 JSON 一律降级为空列表，绝不阻断 Trace 读取。"""
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        return parsed if isinstance(parsed, list) else []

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
