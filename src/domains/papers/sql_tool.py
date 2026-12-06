# -*- coding: utf-8 -*-
"""学术论文插件只读 SQLite 工具（四层安全防线：语法校验 + 物理只读 + Authorizer 白名单仅放行 academic_papers + 超时熔断）。"""
from __future__ import annotations

import asyncio
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

from src.core.agent.tools import ToolSpec
from src.core.storage import SQLiteStore

_FORBIDDEN_SQL_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "attach",
    "detach",
    "pragma",
    "vacuum",
    "trigger",
    "reindex",
    "grant",
    "revoke",
    "commit",
    "rollback",
)

ALLOWED_PAPERS_SQL_TABLES: FrozenSet[str] = frozenset({"academic_papers"})

PAPERS_SCHEMA_HINT = """表名：academic_papers（通用学术论文结构化摘要与指标表，主键 doc_id）
列说明：
  - doc_id             TEXT     文档唯一 ID
  - title              TEXT     论文完整标题
  - authors            TEXT     主要作者（前 3 位，超过则含 et al.）
  - year               INTEGER  发表或预印本年份（4 位整型，如 2017、2023）
  - venue              TEXT     发表会议/期刊或 arXiv（如 NeurIPS、ICLR、ACL、arXiv）
  - arxiv_id           TEXT     arXiv 编号（如 '1706.03762'、'2310.11511'）
  - doi                TEXT     DOI 标识符（可能为空）
  - research_problem   TEXT     论文解决的核心研究问题概述
  - core_method        TEXT     论文核心方法与架构创新概述
  - datasets_json      TEXT     评测数据集 JSON 数组字符串（可用 LIKE '%名称%' 筛选）
  - key_metrics_json   TEXT     经原文回溯校验的关键实验指标 JSON 数组（含 metric_name / dataset / value / source_page）
  - limitations        TEXT     作者声明的局限性
  - source_pages_json  TEXT     主要章节页码映射 JSON
  - audit_flags_json   TEXT     抽取校验标记 JSON
  - extraction_source  TEXT     抽取来源（rule / rule+llm）

安全与查询提示：
  - 仅允许只读 SELECT 查询 `academic_papers` 单表，严禁访问 financial_metrics、messages、sessions、traces、sqlite_master 等其他表。
  - 跨论文按年份统计、方法对比、数据集覆盖排查时优先用本工具；需要具体算法公式、超参数或完整消融表原文细节时请结合 `rag_search`。"""


def clean_sql(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip().rstrip(";").strip()


def check_papers_sql_safety(sql: str) -> Tuple[bool, str]:
    """闸门 1：单条 SELECT/WITH 语法校验（禁止分号、注释与写/DDL 关键字）。"""
    s = clean_sql(sql)
    if not s:
        return False, "SQL 不能为空"
    if ";" in s:
        return False, "只允许执行单条 SQL 语句（禁止在语句中间出现分号）"
    if "--" in s or "/*" in s:
        return False, "不允许包含 SQL 注释符号（-- 或 /*）"

    low = s.lower()
    if not (
        low.startswith("select ")
        or low.startswith("select\n")
        or low.startswith("with ")
        or low.startswith("with\n")
    ):
        return False, "只允许 SELECT 或 WITH 只读查询"

    for kw in _FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", low):
            return False, f"检测到禁止关键字: {kw.upper()}"

    if not re.search(r"\bfrom\b", low):
        return False, "缺少 FROM 子句"

    return True, ""


def _build_table_authorizer(allowed_tables: FrozenSet[str]):
    """闸门 2：SQLite C 引擎级编译期表白名单授权器，严守仅放行 academic_papers 且禁止递归 CTE。"""
    allowed_lower = frozenset(t.lower() for t in allowed_tables)

    def _authorizer(
        action_code: int,
        arg1: Optional[str],
        arg2: Optional[str],
        db_name: Optional[str],
        trigger_name: Optional[str],
    ) -> int:
        if action_code == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action_code == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK
        if action_code == sqlite3.SQLITE_READ:
            table = (arg1 or "").strip().lower()
            if not table or table in allowed_lower:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action_code == getattr(sqlite3, "SQLITE_RECURSIVE", 33):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return _authorizer


def execute_papers_readonly_sql(
    db_path: str | Path,
    sql: str,
    max_rows: int = 50,
    timeout_seconds: float = 2.0,
    allowed_tables: FrozenSet[str] = ALLOWED_PAPERS_SQL_TABLES,
) -> Dict[str, Any]:
    """执行受控只读 SQL：mode=ro + set_authorizer 表白名单 + set_progress_handler 超时熔断。"""
    cleaned = clean_sql(sql)
    ok, reason = check_papers_sql_safety(cleaned)
    if not ok:
        return {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 安全校验未通过：{reason}",
            "schema_hint": PAPERS_SCHEMA_HINT,
        }

    resolved = Path(db_path).resolve()
    uri = f"file:{resolved.as_posix()}?mode=ro"
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    timed_out = {"flag": False}

    def _progress_handler() -> int:
        if time.monotonic() >= deadline:
            timed_out["flag"] = True
            return 1
        return 0

    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.set_authorizer(_build_table_authorizer(allowed_tables))
            conn.set_progress_handler(_progress_handler, 1000)
            cur = conn.execute(cleaned)
            rows = cur.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
            columns = [desc[0] for desc in (cur.description or [])]
            records = [dict(r) for r in rows]
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()
        return {
            "ok": True,
            "sql": cleaned,
            "columns": columns,
            "row_count": len(records),
            "truncated": truncated,
            "rows": records,
        }
    except sqlite3.OperationalError as exc:
        if timed_out["flag"] or "interrupted" in str(exc).lower():
            return {
                "ok": False,
                "sql": cleaned,
                "error": f"SQL 执行超时（>{timeout_seconds}s）已被物理中断，请简化查询条件",
                "schema_hint": PAPERS_SCHEMA_HINT,
            }
        return {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 执行失败：{type(exc).__name__}: {exc}",
            "schema_hint": PAPERS_SCHEMA_HINT,
        }
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if "not authorized" in msg.lower():
            msg = (
                f"越权操作被 SQLite 授权器拒绝（仅允许只读访问 {sorted(allowed_tables)} 表，且禁止递归 CTE）: {msg}"
            )
        return {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 安全拦截：{msg}",
            "schema_hint": PAPERS_SCHEMA_HINT,
        }
    except Exception as exc:
        return {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 执行失败：{type(exc).__name__}: {exc}",
            "schema_hint": PAPERS_SCHEMA_HINT,
        }


def build_papers_sql_tool(
    sqlite_store: SQLiteStore,
    timeout_seconds: float = 2.0,
) -> ToolSpec:
    db_path = sqlite_store.db_path

    async def _handler(args: Dict[str, Any]) -> Dict[str, Any]:
        sql = str(args.get("sql") or "")
        return await asyncio.to_thread(
            execute_papers_readonly_sql,
            db_path,
            sql,
            50,
            timeout_seconds,
        )

    return ToolSpec(
        name="query_papers_sql",
        description=(
            "在本地只读 SQLite 学术论文结构化表上执行 SELECT 查询，适用于跨论文按年份/会议/数据集汇总、"
            "方法与局限性横向对比、以及精准查询每篇论文经回溯校验的关键实验指标。\n\n"
            + PAPERS_SCHEMA_HINT
        ),
        parameters={
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "单条标准 SQLite 只读 SELECT 语句，仅限查询 academic_papers 表，严禁写操作或注释",
                }
            },
            "required": ["sql"],
        },
        handler=_handler,
    )
