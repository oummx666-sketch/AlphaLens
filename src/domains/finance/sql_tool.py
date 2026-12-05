# -*- coding: utf-8 -*-
"""金融插件只读 SQLite 工具（三道安全闸门 + 多期 financial_metrics 查询）。"""
from __future__ import annotations

import asyncio
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.core.agent.tools import ToolSpec
from src.core.storage import SQLiteStore

_FORBIDDEN_SQL_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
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

FINANCIAL_SCHEMA_HINT = """表名：financial_metrics（多期 A 股财务指标表，联合主键 (stock_code, period)）
列说明：
  - stock_code         TEXT  6位股票代码，如 '600519'
  - period             TEXT  报告期，如 '2025A'（2025年报）、'2026Q3'（2026三季报）
  - company_name       TEXT  公司简称，如 '贵州茅台'、'万科A'
  - report_type        TEXT  报告类型：'A' | 'Q3' | 'H1' | 'Q1'
  - revenue_yi         REAL  营业收入（亿元）
  - revenue_yoy        REAL  营收同比增速（%）
  - net_profit_yi      REAL  归母净利润（亿元，亏损为负）
  - net_profit_yoy     REAL  归母净利润同比增速（%）
  - deducted_profit_yi REAL  扣非归母净利润（亿元）
  - cashflow_yi        REAL  经营活动现金流量净额（亿元）
  - total_assets_yi    REAL  期末总资产（亿元）
  - roe                REAL  加权平均净资产收益率（%）
  - eps                REAL  基本每股收益（元/股）
  - extraction_source  TEXT  数据抽取来源（rule / rule+llm / llm）

口径与防错提醒：
  - 金额单位一律是「亿元」，不要再乘除 1e8。
  - 字段可能为 NULL（原文未披露），排序/聚合时务必加 WHERE 字段 IS NOT NULL，严禁 COALESCE(..., 0)。
  - 净利率无独立列，可现场算 ROUND(net_profit_yi * 100.0 / revenue_yi, 2) 或取出原始值再用 python_calculator 计算。"""


def clean_sql(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip().rstrip(";").strip()


def check_sql_safety(sql: str) -> Tuple[bool, str]:
    """闸门 1：严格语法白名单校验（单条 SELECT/WITH、无任何写操作/元数据变更关键字）。"""
    s = clean_sql(sql)
    if not s:
        return False, "SQL 不能为空"
    if ";" in s:
        return False, "只允许执行单条 SQL 语句（禁止在语句中间出现分号）"
    # 剔除 SQL 注释避免绕过检测
    if "--" in s or "/*" in s:
        return False, "不允许包含 SQL 注释符号（-- 或 /*）"

    low = s.lower()
    if not (low.startswith("select ") or low.startswith("select\n") or low.startswith("with ")):
        return False, "只允许 SELECT 或 WITH 只读查询"

    for kw in _FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", low):
            return False, f"检测到禁止关键字: {kw.upper()}"

    if not re.search(r"\bfrom\b", low):
        return False, "缺少 FROM 子句"

    return True, ""


def execute_readonly_sql(
    db_path: str | Path, sql: str, max_rows: int = 50
) -> Dict[str, Any]:
    """闸门 2 + 闸门 3：物理只读连接执行，行数截断保护，错误结构化回传便于 Agent 自修正。"""
    cleaned = clean_sql(sql)
    ok, reason = check_sql_safety(cleaned)
    if not ok:
        return {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 安全校验未通过：{reason}",
            "schema_hint": FINANCIAL_SCHEMA_HINT,
        }

    resolved = Path(db_path).resolve()
    uri = f"file:{resolved.as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(cleaned)
            rows = cur.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
            columns = [desc[0] for desc in (cur.description or [])]
            records = [dict(r) for r in rows]
        finally:
            conn.close()
        return {
            "ok": True,
            "sql": cleaned,
            "columns": columns,
            "row_count": len(records),
            "truncated": truncated,
            "rows": records,
        }
    except Exception as exc:
        return {
            "ok": False,
            "sql": cleaned,
            "error": f"SQL 执行失败：{type(exc).__name__}: {exc}",
            "schema_hint": FINANCIAL_SCHEMA_HINT,
        }


def build_sql_tool(sqlite_store: SQLiteStore) -> ToolSpec:
    db_path = sqlite_store.db_path

    async def _handler(args: Dict[str, Any]) -> Dict[str, Any]:
        sql = str(args.get("sql") or "")
        return await asyncio.to_thread(execute_readonly_sql, db_path, sql)

    return ToolSpec(
        name="query_financial_sql",
        description=(
            "在本地只读 SQLite 财务指标库上执行 SELECT 查询，适用于跨公司排名、极值、汇总、筛选（如亏损名单）"
            "以及同一公司多报告期（如 2025A vs 2026Q3）精准财务数值查询。\n\n"
            + FINANCIAL_SCHEMA_HINT
        ),
        parameters={
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "单条标准 SQLite 只读 SELECT 语句，严禁写操作或注释",
                }
            },
            "required": ["sql"],
        },
        handler=_handler,
    )
