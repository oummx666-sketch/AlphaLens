# -*- coding: utf-8 -*-
"""金融财报领域插件实现。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.ingestion.models import ParsedPage, TableRuleSet
from src.core.llm import LLMClient
from src.core.storage import SQLiteStore
from src.domains.base import DomainPlugin

from .extractor import ensure_finance_schema, extract_and_save_financial_metrics
from .metadata import FINANCE_TABLE_RULES, extract_finance_metadata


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
