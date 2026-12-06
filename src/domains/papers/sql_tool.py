# -*- coding: utf-8 -*-
"""学术论文插件只读 SQLite 工具（复用通用底座四层安全引擎 src.core.storage.readonly_sql）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, FrozenSet

from src.core.agent.tools import ToolSpec
from src.core.storage import (
    SQLiteStore,
    build_readonly_sql_tool,
    check_sql_safety as check_papers_sql_safety,
    clean_sql,
    execute_readonly_sql as _core_execute_readonly_sql,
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


def execute_papers_readonly_sql(
    db_path: str | Path,
    sql: str,
    max_rows: int = 50,
    timeout_seconds: float = 2.0,
    allowed_tables: FrozenSet[str] = ALLOWED_PAPERS_SQL_TABLES,
) -> Dict[str, Any]:
    return _core_execute_readonly_sql(
        db_path,
        sql,
        allowed_tables=allowed_tables,
        schema_hint=PAPERS_SCHEMA_HINT,
        max_rows=max_rows,
        timeout_seconds=timeout_seconds,
    )


def build_papers_sql_tool(
    sqlite_store: SQLiteStore,
    timeout_seconds: float = 2.0,
) -> ToolSpec:
    return build_readonly_sql_tool(
        sqlite_store,
        tool_name="query_papers_sql",
        description=(
            "在本地只读 SQLite 学术论文结构化表上执行 SELECT 查询，适用于跨论文按年份/会议/数据集汇总、"
            "方法与局限性横向对比、以及精准查询每篇论文经回溯校验的关键实验指标。"
        ),
        schema_hint=PAPERS_SCHEMA_HINT,
        allowed_tables=ALLOWED_PAPERS_SQL_TABLES,
        timeout_seconds=timeout_seconds,
    )


__all__ = [
    "ALLOWED_PAPERS_SQL_TABLES",
    "PAPERS_SCHEMA_HINT",
    "build_papers_sql_tool",
    "check_papers_sql_safety",
    "clean_sql",
    "execute_papers_readonly_sql",
]
