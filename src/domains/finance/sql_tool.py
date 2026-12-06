# -*- coding: utf-8 -*-
"""金融插件只读 SQLite 工具（复用通用底座四层安全引擎 src.core.storage.readonly_sql）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, FrozenSet

from src.core.agent.tools import ToolSpec
from src.core.storage import (
    SQLiteStore,
    build_readonly_sql_tool,
    check_sql_safety,
    clean_sql,
    execute_readonly_sql as _core_execute_readonly_sql,
)

ALLOWED_SQL_TABLES: FrozenSet[str] = frozenset({"financial_metrics"})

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
  - 仅允许查询 `financial_metrics` 单表，禁止访问系统会话/消息/日志等其他表。
  - 金额单位一律是「亿元」，不要再乘除 1e8。
  - 字段可能为 NULL（原文未披露），排序/聚合时务必加 WHERE 字段 IS NOT NULL，严禁 COALESCE(..., 0)。
  - 净利率无独立列，可现场算 ROUND(net_profit_yi * 100.0 / revenue_yi, 2) 或取出原始值再用 python_calculator 计算。"""


def execute_readonly_sql(
    db_path: str | Path,
    sql: str,
    max_rows: int = 50,
    timeout_seconds: float = 2.0,
    allowed_tables: FrozenSet[str] = ALLOWED_SQL_TABLES,
) -> Dict[str, Any]:
    return _core_execute_readonly_sql(
        db_path,
        sql,
        allowed_tables=allowed_tables,
        schema_hint=FINANCIAL_SCHEMA_HINT,
        max_rows=max_rows,
        timeout_seconds=timeout_seconds,
    )


def build_sql_tool(
    sqlite_store: SQLiteStore,
    timeout_seconds: float = 2.0,
) -> ToolSpec:
    return build_readonly_sql_tool(
        sqlite_store,
        tool_name="query_financial_sql",
        description=(
            "在本地只读 SQLite 财务指标库上执行 SELECT 查询，适用于跨公司排名、极值、汇总、筛选（如亏损名单）"
            "以及同一公司多报告期（如 2025A vs 2026Q3）精准财务数值查询。"
        ),
        schema_hint=FINANCIAL_SCHEMA_HINT,
        allowed_tables=ALLOWED_SQL_TABLES,
        timeout_seconds=timeout_seconds,
    )


__all__ = [
    "ALLOWED_SQL_TABLES",
    "FINANCIAL_SCHEMA_HINT",
    "build_sql_tool",
    "check_sql_safety",
    "clean_sql",
    "execute_readonly_sql",
]
