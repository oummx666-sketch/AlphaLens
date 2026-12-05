# -*- coding: utf-8 -*-
"""金融财报领域插件实现。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.agent.tools import ToolSpec
from src.core.ingestion.models import ParsedPage, TableRuleSet
from src.core.llm import LLMClient
from src.core.retrieval import HybridRetriever
from src.core.storage import SQLiteStore
from src.domains.base import DomainPlugin

from .calc_tool import build_calculator_tool
from .extractor import ensure_finance_schema, extract_and_save_financial_metrics
from .metadata import FINANCE_TABLE_RULES, extract_finance_metadata
from .sql_tool import build_sql_tool

FINANCE_SYSTEM_PROMPT_ADDON = """【金融财报领域分析准则】
1. 跨公司排名、筛选（如亏损名单）、汇总统计，或查询某公司单一/多期核心财务指标（营收、归母净利、扣非、现金流、总资产、ROE、EPS），优先调用 `query_financial_sql`。
2. 涉及任何数值计算（净利率、同比差值、占比、倍数等），严禁心算，必须调用 `python_calculator`。
3. 查询财报正文细节、主要风险、主营业务、管理层讨论、前十大股东、附注说明时，调用 `rag_search`；已知目标公司股票代码或报告期（如 '2025A'、'2026Q3'）时，尽量在 `filters` 中精确过滤以提高召回精度；如不确定库内有哪些公司或报告期，先调 `list_documents` 或 `query_financial_sql`。
4. 回答中所有金额需标明单位（亿元/元），并注明对应公司、报告期与原文页码（或 SQL/计算过程）；表中为 NULL 或检索未命中时明确说明未披露。"""


class FinancePlugin(DomainPlugin):
    """面向 A 股上市公司定期报告的可插拔领域插件。"""

    @property
    def name(self) -> str:
        return "finance"

    def get_user_dict_paths(self) -> List[Path]:
        dict_path = Path(__file__).resolve().parent / "finance_dict.txt"
        return [dict_path] if dict_path.exists() else []

    def get_table_rules(self) -> Optional[TableRuleSet]:
        return FINANCE_TABLE_RULES

    def get_tools(
        self,
        sqlite_store: SQLiteStore,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ) -> List[ToolSpec]:
        ensure_finance_schema(sqlite_store)
        return [
            build_sql_tool(sqlite_store),
            build_calculator_tool(),
        ]

    def get_system_prompt_addon(self) -> str:
        return FINANCE_SYSTEM_PROMPT_ADDON

    def extract_doc_metadata(
        self, pdf_path: Path, pages: List[ParsedPage]
    ) -> Dict[str, Any]:
        return extract_finance_metadata(pdf_path, pages)

    async def on_document_ingested(
        self,
        *,
        doc_id: str,
        pdf_path: Path,
        pages: List[ParsedPage],
        metadata: Dict[str, Any],
        sqlite_store: SQLiteStore,
        llm_client: Optional[LLMClient] = None,
        skip_structured: bool = False,
    ) -> Dict[str, Any]:
        ensure_finance_schema(sqlite_store)
        return await extract_and_save_financial_metrics(
            doc_id=doc_id,
            pages=pages,
            metadata=metadata,
            sqlite_store=sqlite_store,
            llm_client=llm_client,
            skip_structured=skip_structured,
        )
