# -*- coding: utf-8 -*-
"""通用只读 SQLite 四层安全查询引擎（语法校验 + 物理只读 + Authorizer 表白名单 + ProgressHandler 超时熔断）。"""
from __future__ import annotations

import asyncio
import re
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Optional, Tuple

if TYPE_CHECKING:
    from src.core.agent.tools import ToolSpec
    from src.core.storage.sqlite_store import SQLiteStore

# 拦截 DDL/DML/事务指令，同时放行合法只读函数如 REPLACE()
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


def clean_sql(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip().rstrip(";").strip()


def check_sql_safety(sql: str) -> Tuple[bool, str]:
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
    """闸门 2：SQLite C 引擎编译期表白名单授权器，严守仅放行白名单表且禁止递归 CTE。"""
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
            # 无表表达式或 CTE 虚拟表 arg1 为空字符串；真实物理表必须严格命中白名单
            if not table or table in allowed_lower:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action_code == getattr(sqlite3, "SQLITE_RECURSIVE", 33):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return _authorizer


def execute_readonly_sql(
    db_path: str | Path,
    sql: str,
    *,
    allowed_tables: FrozenSet[str],
    schema_hint: str = "",
    max_rows: int = 50,
    timeout_seconds: float = 2.0,
) -> Dict[str, Any]:
    """执行四层安全保护的只读 SQL 查询：语法门控 + mode=ro + Authorizer 白名单 + 物理超时熔断。"""
    cleaned = clean_sql(sql)
    ok, reason = check_sql_safety(cleaned)
    if not ok:
        err_out: Dict[str, Any] = {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 安全校验未通过：{reason}",
        }
        if schema_hint:
            err_out["schema_hint"] = schema_hint
        return err_out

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
        budget = max(0.1, float(timeout_seconds))
        conn = sqlite3.connect(uri, uri=True, timeout=budget)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(budget * 1000)}")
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
            msg = f"SQL 执行超时（>{timeout_seconds}s）已被物理中断，请简化查询条件"
        else:
            msg = f"SQL 执行失败：{type(exc).__name__}: {exc}"
        err_out = {"ok": False, "sql": cleaned, "error": msg}
        if schema_hint:
            err_out["schema_hint"] = schema_hint
        return err_out
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if "not authorized" in msg.lower():
            msg = (
                f"越权操作被 SQLite 授权器拒绝（仅允许只读访问 {sorted(allowed_tables)} 表，且禁止递归 CTE）: {msg}"
            )
        err_out = {"ok": False, "sql": cleaned, "error": f"SQL 安全拦截：{msg}"}
        if schema_hint:
            err_out["schema_hint"] = schema_hint
        return err_out
    except Exception as exc:
        err_out = {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 执行失败：{type(exc).__name__}: {exc}",
        }
        if schema_hint:
            err_out["schema_hint"] = schema_hint
        return err_out


def build_readonly_sql_tool(
    sqlite_store: "SQLiteStore",
    *,
    tool_name: str,
    description: str,
    schema_hint: str,
    allowed_tables: FrozenSet[str],
    sql_param_desc: Optional[str] = None,
    max_rows: int = 50,
    timeout_seconds: float = 2.0,
) -> "ToolSpec":
    """通用只读 SQL 工具工厂，供通用底座与各垂直领域插件统一复用。"""
    from src.core.agent.tools import ToolSpec

    db_path = sqlite_store.db_path
    tables_desc = ", ".join(sorted(allowed_tables))
    param_desc = sql_param_desc or (
        f"单条标准 SQLite 只读 SELECT 语句，仅限查询 {tables_desc} 表，严禁写操作或注释"
    )

    async def _handler(args: Dict[str, Any]) -> Dict[str, Any]:
        sql = str(args.get("sql") or "")
        return await asyncio.to_thread(
            execute_readonly_sql,
            db_path,
            sql,
            allowed_tables=allowed_tables,
            schema_hint=schema_hint,
            max_rows=max_rows,
            timeout_seconds=timeout_seconds,
        )

    full_desc = f"{description.strip()}\n\n{schema_hint.strip()}" if schema_hint else description
    return ToolSpec(
        name=tool_name,
        description=full_desc,
        parameters={
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": param_desc,
                }
            },
            "required": ["sql"],
        },
        handler=_handler,
    )
