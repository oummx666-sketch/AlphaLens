# -*- coding: utf-8 -*-
"""通用底座领域插件契约（定义在 core 层，彻底消除 core -> domains 反向依赖）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from src.core.agent.tools import ToolSpec
    from src.core.ingestion.models import ParsedPage, TableRuleSet
    from src.core.llm import LLMClient
    from src.core.retrieval import HybridRetriever
    from src.core.storage import SQLiteStore


class DomainPlugin(ABC):
    """垂直领域插件契约，负责向通用底座注入词典、解析规则、元数据、路由、工具与提示扩展。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """插件唯一标识，如 'general'、'finance' 或其他业务领域名。"""

    @property
    def description(self) -> str:
        return f"{self.name} domain plugin"

    def ensure_schema(self, sqlite_store: SQLiteStore) -> None:
        """初始化该插件在 SQLite 中的专属表结构（默认无额外表）。"""
        return None

    def get_user_dict_paths(self) -> List[Path]:
        return []

    def get_table_rules(self) -> Optional[TableRuleSet]:
        return None

    def get_filter_hint(self) -> str:
        """返回本领域支持的元数据过滤字段说明，注入到通用检索工具 Schema 中。"""
        return "可选元数据精确过滤条件字典，例如按文档标签或来源过滤：{\"doc_label\": \"示例文档\"}"

    def get_list_documents_hint(self) -> str:
        """返回列举文档工具的领域补充说明。"""
        return "列出当前知识库中所有已入库的文档清单、页数和元数据，用于确认数据覆盖范围。"

    def extract_query_filters(
        self, query: str, sqlite_store: SQLiteStore
    ) -> Dict[str, Any]:
        """从自然语言提问中确定性地推导可选元数据过滤条件（默认不附加过滤）。"""
        return {}

    def get_tools(
        self,
        sqlite_store: SQLiteStore,
        hybrid_retriever: Optional["HybridRetriever"] = None,
    ) -> List["ToolSpec"]:
        """返回领域专属 Agent 工具列表（默认无额外工具）。"""
        return []

    def get_system_prompt_addon(self) -> str:
        """返回追加到通用底座 System Prompt 之后的领域分析规范。"""
        return ""

    def register_routes(
        self, app: Any, get_container: Callable[[], Any]
    ) -> None:
        """允许领域插件向 FastAPI 动态注册专属 API 路由，底座无需硬编码任何领域接口。"""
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

    @property
    def description(self) -> str:
        return "通用 PDF 文档解析、混合检索与多步问答插件（无领域专属假设）"
