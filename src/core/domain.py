# -*- coding: utf-8 -*-
"""通用底座领域插件契约与开箱即用 GeneralPlugin（定义在 core 层，严守零垂直领域耦合）。"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

import pymupdf

if TYPE_CHECKING:
    from src.core.agent.tools import ToolSpec
    from src.core.ingestion.models import ParsedPage, TableRuleSet
    from src.core.llm import LLMClient
    from src.core.retrieval import HybridRetriever
    from src.core.storage import SQLiteStore

_GENERAL_DOC_TYPE_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("合同协议", ("甲方", "乙方", "合同编号", "违约责任", "协议书", "contract", "agreement", "hereby agree")),
    ("招标与投标文件", ("招标文件", "投标人", "报价表", "评标办法", "中标", "request for proposal", "rfp", "tender")),
    ("技术手册与规范", ("datasheet", "specification", "user manual", "api reference", "architecture", "使用手册", "技术规范", "规格书", "接口文档", "操作指南")),
    ("规章制度与政策", ("管理办法", "规章制度", "实施细则", "通知", "规定", "policy", "compliance", "guideline")),
    ("研究与分析报告", ("abstract", "introduction", "methodology", "executive summary", "研究报告", "白皮书", "分析报告", "调查报告", "摘要")),
)

_GENERAL_SQL_SCHEMA_HINT = """表名：doc_summaries（通用域 `domain='general'` 文档结构化画像索引表，主键 doc_id）
列说明：
  - doc_id            TEXT     文档唯一 ID
  - title             TEXT     文档标题
  - doc_type          TEXT     自动识别的文档类型（如 合同协议 / 招标与投标文件 / 技术手册与规范 / 规章制度与政策 / 研究与分析报告 / 通用文档）
  - key_entities_json TEXT     提取的核心实体或关键词 JSON 数组（可用 LIKE '%关键词%' 筛选）
  - summary           TEXT     文档核心内容与表格清单摘要
  - table_count       INTEGER  文档内抽取出的结构化表格总数
  - page_count        INTEGER  文档总页数
  - updated_at        TEXT     更新时间

安全与查询提示：
  - 仅允许只读 SELECT 查询 `doc_summaries` 单表，严禁访问其他系统表或业务表。
  - 注意：`doc_summaries` 仅收录通过通用域（`domain='general'`）入库的文档；若需盘点全库（含所有垂直领域）文档总览，请调用 `list_documents`。"""

_GENERAL_SYSTEM_PROMPT_ADDON = """【通用文档分析准则】
1. `list_documents` 覆盖全库所有已入库文档（含各垂直领域），`query_general_docs_sql` 仅查询通过通用域（`domain='general'`）入库的文档画像表 `doc_summaries`。盘点全库总文档数或跨领域覆盖范围时优先调用 `list_documents`；筛选或汇总通用域文档类型、页数与表格数时调用 `query_general_docs_sql`。
2. 查询具体条款、技术参数、正文细节与完整表格数据时，调用 `rag_search` 并注明来源文档与页码。
3. 涉及任何差值、占比、合计、倍数、增速等数值计算，严禁心算，必须调用 `python_calculator`。
4. 检索与摘要表均未命中时明确说明资料中未披露，绝不凭猜测补齐数据。"""


_SCHEMA_INIT_LOCK = threading.Lock()
_SCHEMA_INITIALIZED: Set[Tuple[str, Any]] = set()


def _schema_init_key(sqlite_store: "SQLiteStore") -> str:
    """按 db_path 归一的建表完成标记键；内存库以实例身份区分，避免同进程串库。"""
    raw = getattr(sqlite_store, "db_path", None)
    if raw is None:
        return f"instance:{id(sqlite_store)}"
    text = str(raw)
    if text == ":memory:":
        return f"memory:{id(sqlite_store)}"
    try:
        return str(Path(text).resolve())
    except OSError:
        return text


def ensure_schema_once(
    sqlite_store: "SQLiteStore",
    initializer: Callable[["SQLiteStore"], None],
) -> None:
    """进程内按 (db_path, 建表函数) 只执行一次 DDL（持锁登记，避免 to_thread 并发下 check-then-set 竞态）。"""
    key = (_schema_init_key(sqlite_store), initializer)
    with _SCHEMA_INIT_LOCK:
        if key in _SCHEMA_INITIALIZED:
            return
        initializer(sqlite_store)
        _SCHEMA_INITIALIZED.add(key)


def ensure_general_schema(sqlite_store: "SQLiteStore") -> None:
    """初始化通用文档画像索引表 doc_summaries。"""
    with sqlite_store.lock:
        sqlite_store.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS doc_summaries (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                doc_type TEXT NOT NULL DEFAULT '通用文档',
                key_entities_json TEXT NOT NULL DEFAULT '[]',
                summary TEXT NOT NULL DEFAULT '',
                table_count INTEGER NOT NULL DEFAULT 0,
                page_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_doc_summaries_type ON doc_summaries(doc_type);
            """
        )
        sqlite_store.conn.commit()


def _read_pdf_embedded_title(pdf_path: Path) -> str:
    try:
        doc = pymupdf.open(str(pdf_path))
        try:
            raw_title = str((doc.metadata or {}).get("title") or "").strip()
        finally:
            doc.close()
    except Exception:
        return ""
    if not raw_title or len(raw_title) < 3 or len(raw_title) > 160:
        return ""
    low = raw_title.lower()
    if low.startswith(("microsoft word", "untitled", "powerpoint", "document")) or low.endswith(".docx"):
        return ""
    return re.sub(r"\s+", " ", raw_title).strip()


def _infer_general_title(pdf_path: Path, pages: List["ParsedPage"]) -> str:
    embedded = _read_pdf_embedded_title(pdf_path)
    if embedded:
        return embedded
    if pages:
        for raw_ln in (pages[0].raw_text or "").splitlines()[:15]:
            ln = re.sub(r"\s+", " ", raw_ln).strip(" -:|")
            if 4 <= len(ln) <= 100 and not re.fullmatch(r"[\d\W]+", ln):
                return ln
    return pdf_path.stem


def _infer_general_doc_type(head_text: str, file_name: str) -> str:
    combined = f"{file_name}\n{head_text[:3000]}".lower()
    for dtype, keywords in _GENERAL_DOC_TYPE_RULES:
        if any(kw in combined for kw in keywords):
            return dtype
    return "通用文档"


def _extract_general_entities(head_text: str, title: str) -> List[str]:
    """轻量确定性提取文档关键实体/专业术语（书名号/大写缩写/机构实体词）。"""
    sample = f"{title}\n{head_text[:4000]}"
    entities: List[str] = []
    # 1. 中文书名号与机构名
    for m in re.finditer(r"《([^》]{2,30})》", sample):
        entities.append(m.group(1).strip())
    for m in re.finditer(
        r"[\u4e00-\u9fff]{2,14}(?:有限公司|股份有限公司|集团|委员会|研究院|大学|中心|部|局)",
        sample,
    ):
        entities.append(m.group(0).strip())
    # 2. 英文专有缩写/型号（长度 2~14，含大写或数字）
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9\-]{2,14}\b", sample):
        tok = m.group(0)
        if any(ch.isdigit() for ch in tok) or (sum(1 for ch in tok if ch.isupper()) >= 2):
            if tok not in ("PDF", "HTTP", "HTTPS", "UTF", "URL"):
                entities.append(tok)

    uniq: List[str] = []
    for e in entities:
        if e and e not in uniq:
            uniq.append(e)
        if len(uniq) >= 8:
            break
    return uniq


def _build_general_summary(pages: List["ParsedPage"], doc_type: str) -> str:
    table_names: List[str] = []
    for p in pages:
        for t in p.tables:
            if t.table_name and t.table_name != "未命名表格" and t.table_name not in table_names:
                table_names.append(t.table_name)
    first_snippet = ""
    if pages:
        raw = re.sub(r"\s+", " ", (pages[0].clean_text or pages[0].raw_text or "")).strip()
        first_snippet = raw[:280]
    parts = [f"类型：{doc_type}，共 {len(pages)} 页"]
    if table_names:
        parts.append("主要表格：" + "、".join(table_names[:6]))
    if first_snippet:
        parts.append("首段摘录：" + first_snippet)
    return "；".join(parts)[:600]


def _load_general_summaries(sqlite_store: "SQLiteStore") -> Dict[str, Any]:
    """同步纯函数：建表 + 取数 + 组装响应字典（整体丢进线程池，事件循环零阻塞）。"""
    ensure_schema_once(sqlite_store, ensure_general_schema)
    with sqlite_store.lock:
        rows = sqlite_store.conn.execute(
            """
            SELECT doc_id, title, doc_type, key_entities_json, summary,
                   table_count, page_count, updated_at
            FROM doc_summaries
            ORDER BY updated_at DESC
            """
        ).fetchall()
    items: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["key_entities"] = json.loads(d.pop("key_entities_json", "[]") or "[]")
        items.append(d)
    return {"total": len(items), "items": items}


class DomainPlugin(ABC):
    """垂直领域插件契约，负责向通用底座注入词典、解析规则、元数据、路由、工具与提示扩展。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """插件唯一标识，如 'general' 或具体业务领域名。"""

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
        return '可选元数据精确过滤条件字典，例如按文档标签或类型过滤：{"doc_label": "示例文档"}'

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

    async def enrich_doc_metadata(
        self,
        pdf_path: Path,
        pages: List[ParsedPage],
        base_metadata: Dict[str, Any],
        llm_client: Optional[LLMClient] = None,
    ) -> Dict[str, Any]:
        """在切块与写入 Qdrant 前补充/精修权威文档元数据（单一真相源钩子）。"""
        return dict(base_metadata)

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
        """文档入库完成后的领域钩子（如结构化指标落表），默认空操作。"""
        return {}

    def on_document_deleted(
        self, doc_id: str, sqlite_store: SQLiteStore
    ) -> None:
        """文档删除或覆盖重传时的领域业务表清理钩子，默认空操作。"""
        return None


class GeneralPlugin(DomainPlugin):
    """开箱即用的通用文档分析插件（自适应画像 + doc_summaries 只读 SQL + 通用 AST 计算器）。"""

    @property
    def name(self) -> str:
        return "general"

    @property
    def description(self) -> str:
        return "通用 PDF 智能解析、自动文档画像、混合检索与可审计问答插件（支持任意未知领域）"

    def ensure_schema(self, sqlite_store: SQLiteStore) -> None:
        ensure_general_schema(sqlite_store)

    def get_filter_hint(self) -> str:
        return '可选元数据精确过滤条件字典，例如按文档类型或标签过滤：{"doc_type": "技术手册与规范", "doc_label": "示例文档"}'

    def get_tools(
        self,
        sqlite_store: SQLiteStore,
        hybrid_retriever: Optional["HybridRetriever"] = None,
    ) -> List["ToolSpec"]:
        from src.core.agent.calculator import build_calculator_tool
        from src.core.config import get_settings
        from src.core.storage.readonly_sql import build_readonly_sql_tool

        ensure_schema_once(sqlite_store, ensure_general_schema)
        timeout_sec = float(get_settings().sql_query_timeout_seconds)
        return [
            build_readonly_sql_tool(
                sqlite_store,
                tool_name="query_general_docs_sql",
                description=(
                    "在本地只读 SQLite 通用文档画像索引表（doc_summaries）上执行 SELECT 查询，"
                    "适用于统计文档数量、按文档类型分组、汇总页数/表格数以及快速检索文档标题与实体摘要。"
                ),
                schema_hint=_GENERAL_SQL_SCHEMA_HINT,
                allowed_tables=frozenset({"doc_summaries"}),
                timeout_seconds=timeout_sec,
            ),
            build_calculator_tool(),
        ]

    def get_system_prompt_addon(self) -> str:
        return _GENERAL_SYSTEM_PROMPT_ADDON

    def register_routes(
        self, app: Any, get_container: Callable[[], Any]
    ) -> None:
        @app.get("/api/general/summaries")
        async def list_general_summaries() -> Dict[str, Any]:
            c = get_container()
            # 建表 + SQLite 取数 + 字典组装全部下沉线程池，慢查询不再堵住事件循环
            return await asyncio.to_thread(_load_general_summaries, c.sqlite_store)

    def extract_doc_metadata(
        self, pdf_path: Path, pages: List[ParsedPage]
    ) -> Dict[str, Any]:
        head_text = "\n".join((p.raw_text or "") for p in pages[:2])
        title = _infer_general_title(pdf_path, pages)
        doc_type = _infer_general_doc_type(head_text, pdf_path.name)
        entities = _extract_general_entities(head_text, title)
        short_title = title if len(title) <= 64 else title[:61].rstrip() + "..."
        return {
            "title": title,
            "doc_type": doc_type,
            "key_entities": entities,
            "doc_label": f"[{doc_type}] {short_title}",
        }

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
        ensure_general_schema(sqlite_store)
        title = str(metadata.get("title") or pdf_path.stem).strip()
        doc_type = str(metadata.get("doc_type") or "通用文档").strip()
        entities = list(metadata.get("key_entities") or [])
        table_count = sum(len(p.tables) for p in pages)
        page_count = len(pages)
        summary = _build_general_summary(pages, doc_type)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with sqlite_store.lock:
            sqlite_store.conn.execute(
                """
                INSERT INTO doc_summaries (
                    doc_id, title, doc_type, key_entities_json, summary,
                    table_count, page_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    doc_type = excluded.doc_type,
                    key_entities_json = excluded.key_entities_json,
                    summary = excluded.summary,
                    table_count = excluded.table_count,
                    page_count = excluded.page_count,
                    updated_at = excluded.updated_at
                """,
                (
                    doc_id,
                    title,
                    doc_type,
                    json.dumps(entities, ensure_ascii=False),
                    summary,
                    table_count,
                    page_count,
                    now,
                ),
            )
            sqlite_store.conn.commit()
        return {
            "status": "saved",
            "doc_id": doc_id,
            "title": title,
            "doc_type": doc_type,
            "table_count": table_count,
            "page_count": page_count,
        }

    def on_document_deleted(
        self, doc_id: str, sqlite_store: SQLiteStore
    ) -> None:
        ensure_general_schema(sqlite_store)
        with sqlite_store.lock:
            sqlite_store.conn.execute(
                "DELETE FROM doc_summaries WHERE doc_id = ?", (doc_id,)
            )
            sqlite_store.conn.commit()
