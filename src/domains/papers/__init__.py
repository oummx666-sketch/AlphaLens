# -*- coding: utf-8 -*-
"""通用学术论文领域插件包导出。"""
from .extractor import ensure_papers_schema, extract_and_save_paper_record
from .fetcher import PaperFetchResult, fetch_arxiv_papers
from .metadata import PAPERS_TABLE_RULES, extract_paper_metadata
from .plugin import PapersPlugin
from .sql_tool import (
    ALLOWED_PAPERS_SQL_TABLES,
    build_papers_sql_tool,
    check_papers_sql_safety,
    execute_papers_readonly_sql,
)

__all__ = [
    "ALLOWED_PAPERS_SQL_TABLES",
    "PAPERS_TABLE_RULES",
    "PaperFetchResult",
    "PapersPlugin",
    "build_papers_sql_tool",
    "check_papers_sql_safety",
    "ensure_papers_schema",
    "execute_papers_readonly_sql",
    "extract_and_save_paper_record",
    "extract_paper_metadata",
    "fetch_arxiv_papers",
]
