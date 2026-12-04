# -*- coding: utf-8 -*-
"""可插拔领域插件抽象接口。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.ingestion.models import ParsedPage, TableRuleSet
from src.core.llm import LLMClient
from src.core.storage import SQLiteStore


class DomainPlugin(ABC):
    """垂直领域插件契约，负责向通用底座注入词典、解析规则、元数据抽取及后处理逻辑。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """插件标识，如 'general' 或 'finance'。"""

    def get_user_dict_paths(self) -> List[Path]:
        return []

    def get_table_rules(self) -> Optional[TableRuleSet]:
        return None

    def extract_doc_metadata(
        self, pdf_path: Path, pages: List[ParsedPage]
    ) -> Dict[str, Any]:
        return {"doc_label": pdf_path.stem}

    def format_doc_label(self, pdf_path: Path, metadata: Dict[str, Any]) -> str:
        return str(metadata.get("doc_label") or pdf_path.stem)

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
        """文档入库完成后的领域钩子（如结构化指标抽取），默认空操作。"""
        return {}


class GeneralPlugin(DomainPlugin):
    """默认通用文档插件（100% 领域无关）。"""

    @property
    def name(self) -> str:
        return "general"
