# -*- coding: utf-8 -*-
"""通用学术论文领域插件实现（自包含词典、实验表规则、结构化抽取、只读 SQL、计算器与动态 API）。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fastapi import Query

from src.core.agent.calculator import build_calculator_tool
from src.core.agent.tools import ToolSpec
from src.core.domain import DomainPlugin
from src.core.ingestion.models import ParsedPage, TableRuleSet
from src.core.llm import LLMClient
from src.core.retrieval import HybridRetriever
from src.core.storage import SQLiteStore

from .extractor import ensure_papers_schema, extract_and_save_paper_record
from .metadata import PAPERS_TABLE_RULES, extract_paper_metadata
from .sql_tool import build_papers_sql_tool

PAPERS_SYSTEM_PROMPT_ADDON = """【通用学术论文领域分析准则】
1. 跨论文汇总、按年份/会议筛选、统计评测数据集覆盖范围、横向对比多篇论文的研究问题/核心方法/局限性或已校验关键指标时，优先调用 `query_papers_sql` 查询 `academic_papers` 表。
2. 查询单篇论文的算法细节、架构公式、实验设置、完整消融实验表（Ablation Study）或原文论据时，调用 `rag_search`；已知目标论文 `arxiv_id` 或 `year` 时，尽量在 `filters` 中精确过滤；若不确定库内已收录哪些论文，先调 `list_documents` 或 `query_papers_sql`。
3. 涉及任何指标差值（百分点/绝对值提升）、相对提升百分比、延迟加速比、参数压缩比等数值运算，严禁心算，必须调用 `python_calculator`。
4. 回答中所有实验指标与结论必须注明对应论文标题/arXiv 编号及原文页码（或 SQL/计算过程）；若原文未披露相关数据或模型局限性，明确说明“原文未披露”，严禁凭记忆补充未入库论文的数值。"""

_ARXIV_QUERY_RE = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_YEAR_QUERY_RE = re.compile(r"(?<!\d)(199\d|20[0-3]\d)(?!\d)")
_MULTI_PAPER_HINT_RE = re.compile(
    r"(?:对比|比较|所有|全部|分别|汇总|总结|各自|哪些|每篇|跨论文|between|compare|versus|\bvs\.?\b|all papers)",
    re.IGNORECASE,
)
_GENERIC_PREFIX_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "on",
        "in",
        "for",
        "with",
        "towards",
        "toward",
        "survey",
        "review",
        "learning",
        "deep",
        "large",
        "language",
        "models",
        "model",
        "neural",
        "method",
        "paper",
    }
)


def _extract_title_aliases(title: str) -> List[str]:
    """从任意论文标题动态衍生用于检索路由的高区分度简称/短语（零特定学科硬编码）。"""
    t = re.sub(r"\s+", " ", (title or "").strip())
    if not t:
        return []
    aliases: List[str] = []
    if len(t) >= 8:
        aliases.append(t)

    # 1. 冒号前的项目/方法简称，如 "Self-RAG: ...", "LoRA: ...", "ReAct: ..."
    m_colon = re.match(r"^([^:：]{2,40})[:：]", t)
    if m_colon:
        prefix = m_colon.group(1).strip()
        if prefix.lower() not in _GENERIC_PREFIX_STOP and len(prefix) >= 3:
            aliases.append(prefix)

    # 2. 括号内明确标注的简称，如 "... (HyDE)"、"... (RAG)"
    for m_paren in re.finditer(r"[\(（]([A-Za-z][A-Za-z0-9\-]{1,18})[\)）]", t):
        abbr = m_paren.group(1).strip()
        if abbr.lower() not in _GENERIC_PREFIX_STOP and len(abbr) >= 3:
            aliases.append(abbr)

    # 3. 含大写组合或连字符的专有方法词（如 GraphRAG / Self-RAG / BioBERT / ResNet）
    for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{2,20}\b", t):
        has_internal_upper = any(ch.isupper() for ch in tok[1:])
        has_hyphen = "-" in tok and len(tok) >= 5
        if (has_internal_upper or has_hyphen) and tok.lower() not in _GENERIC_PREFIX_STOP:
            aliases.append(tok)

    # 4. 较短的完整标题（如 "Attention Is All You Need"）本身已加入；长标题取前 4 个词短语
    words = t.split()
    if len(words) >= 4:
        lead_phrase = " ".join(words[:4]).strip(" ,:;.-")
        if len(lead_phrase) >= 12:
            aliases.append(lead_phrase)

    # 去重并按长度降序排列
    seen: Set[str] = set()
    uniq: List[str] = []
    for a in sorted(aliases, key=len, reverse=True):
        low = a.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(a)
    return uniq


def _alias_matches_query(alias: str, query_lower: str) -> bool:
    al = alias.lower().strip()
    if not al:
        return False
    # 纯 ASCII 英文/数字/连字符简称使用词边界，防止 "rag" 误命中 "self-rag" / "graphrag" / "paragraph"
    if re.fullmatch(r"[a-z0-9\-\s]+", al):
        escaped = re.escape(al)
        pattern = rf"(?<![a-z0-9\-]){escaped}(?![a-z0-9\-])"
        return re.search(pattern, query_lower) is not None
    return al in query_lower


def _extract_papers_query_filters(
    query: str, sqlite_store: SQLiteStore
) -> Dict[str, Any]:
    """从自然语言学术问句中确定性识别单篇论文过滤条件；跨论文对比时不加单篇过滤。"""
    q = (query or "").strip()
    if not q:
        return {}
    q_low = q.lower()

    # 1. 显式 arXiv ID 优先：唯一命中 1 篇直接锁定，命中 >=2 篇直接放行对比
    explicit_ids = list(dict.fromkeys(_ARXIV_QUERY_RE.findall(q)))
    if len(explicit_ids) == 1:
        return {"arxiv_id": explicit_ids[0]}
    if len(explicit_ids) >= 2:
        return {}

    # 2. 动态扫描库内已入库 papers 文档，做确定性单篇识别
    try:
        docs = sqlite_store.list_documents(only_indexed=True, domain="papers")
    except Exception:
        docs = []
    if not docs:
        return {}

    matched_targets: List[Tuple[str, Dict[str, Any]]] = []
    available_years: Set[int] = set()

    for doc in docs:
        meta = doc.get("metadata") or {}
        title = str(meta.get("title") or "").strip()
        arxiv_id = str(meta.get("arxiv_id") or "").strip()
        doc_label = str(meta.get("doc_label") or doc.get("file_name") or "").strip()
        year = meta.get("year")
        if isinstance(year, int):
            available_years.add(year)

        aliases = _extract_title_aliases(title)
        if any(_alias_matches_query(al, q_low) for al in aliases):
            target_key = arxiv_id or doc_label or str(doc.get("doc_id"))
            filt = {"arxiv_id": arxiv_id} if arxiv_id else {"doc_label": doc_label}
            matched_targets.append((target_key, filt))

    # 仅在唯一命中 1 篇且未包含明显跨篇对比语义时加单篇过滤
    unique_keys = {k for k, _ in matched_targets}
    if len(unique_keys) == 1:
        return matched_targets[0][1]
    if len(unique_keys) >= 2:
        return {}

    # 3. 若未锁定单篇且非跨论文汇总问句，检查唯一年份过滤
    if not _MULTI_PAPER_HINT_RE.search(q):
        years_in_q = {int(y) for y in _YEAR_QUERY_RE.findall(q)}
        valid_years = years_in_q & available_years
        if len(valid_years) == 1:
            return {"year": next(iter(valid_years))}

    return {}


class PapersPlugin(DomainPlugin):
    """面向通用学术论文（跨学科 PDF / arXiv / 顶会期刊）的可插拔领域插件。"""

    @property
    def name(self) -> str:
        return "papers"

    @property
    def description(self) -> str:
        return "通用学术论文分析插件（实验表保真、结构化摘要回溯校验、只读论文 SQL 与计算器）"

    def ensure_schema(self, sqlite_store: SQLiteStore) -> None:
        ensure_papers_schema(sqlite_store)

    def get_user_dict_paths(self) -> List[Path]:
        dict_path = Path(__file__).resolve().parent / "papers_dict.txt"
        return [dict_path] if dict_path.exists() else []

    def get_table_rules(self) -> Optional[TableRuleSet]:
        return PAPERS_TABLE_RULES

    def get_filter_hint(self) -> str:
        return (
            "可选元数据精确过滤条件字典，例如按 arXiv 编号、发表年份或会议过滤："
            '{"arxiv_id": "1706.03762", "year": 2017}'
        )

    def get_list_documents_hint(self) -> str:
        return (
            "列出当前学术论文知识库中所有已入库论文的标题、作者、年份、arXiv 编号与页数，"
            "用于确认论文数据覆盖范围。"
        )

    def extract_query_filters(
        self, query: str, sqlite_store: SQLiteStore
    ) -> Dict[str, Any]:
        return _extract_papers_query_filters(query, sqlite_store)

    def get_tools(
        self,
        sqlite_store: SQLiteStore,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ) -> List[ToolSpec]:
        from src.core.config import get_settings

        ensure_papers_schema(sqlite_store)
        timeout_sec = float(get_settings().sql_query_timeout_seconds)
        return [
            build_papers_sql_tool(sqlite_store, timeout_seconds=timeout_sec),
            build_calculator_tool(
                description=(
                    "基于 AST 的安全精确数学计算器。凡涉及两篇论文实验指标差值、百分点提升、相对增益百分比、"
                    "延迟加速比、参数压缩比等数值运算，必须调用本工具计算，严禁模型心算。"
                ),
                example_hint="纯数学表达式，例如 '84.2 - 79.5' 或 '(28.4 - 25.2) / 25.2 * 100'",
            ),
        ]

    def get_system_prompt_addon(self) -> str:
        return PAPERS_SYSTEM_PROMPT_ADDON

    def register_routes(
        self, app: Any, get_container: Callable[[], Any]
    ) -> None:
        """动态注册学术论文领域专属 API（GET /api/papers），通用底座零改动。"""

        @app.get("/api/papers")
        async def list_papers(
            year: Optional[int] = Query(default=None, description="按发表年份过滤，如 2023"),
            venue: Optional[str] = Query(default=None, description="按会议/期刊过滤，如 NeurIPS / ICLR / arXiv"),
        ) -> Dict[str, Any]:
            c = get_container()
            ensure_papers_schema(c.sqlite_store)
            with c.sqlite_store.lock:
                year_rows = c.sqlite_store.conn.execute(
                    "SELECT DISTINCT year FROM academic_papers WHERE year IS NOT NULL ORDER BY year DESC"
                ).fetchall()
                venue_rows = c.sqlite_store.conn.execute(
                    "SELECT DISTINCT venue FROM academic_papers WHERE venue IS NOT NULL AND venue != '' ORDER BY venue ASC"
                ).fetchall()

                clauses: List[str] = []
                params: List[Any] = []
                if year is not None:
                    clauses.append("year = ?")
                    params.append(int(year))
                if venue and venue.strip() and venue.strip().upper() != "ALL":
                    clauses.append("LOWER(venue) = LOWER(?)")
                    params.append(venue.strip())
                where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                rows = c.sqlite_store.conn.execute(
                    f"""
                    SELECT doc_id, title, authors, year, venue, arxiv_id, doi,
                           research_problem, core_method, datasets_json, key_metrics_json,
                           limitations, source_pages_json, audit_flags_json,
                           extraction_source, updated_at
                    FROM academic_papers
                    {where_sql}
                    ORDER BY year DESC NULLS LAST, title ASC
                    """,
                    params,
                ).fetchall()

            items: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["datasets"] = json.loads(d.pop("datasets_json", "[]") or "[]")
                d["key_metrics"] = json.loads(d.pop("key_metrics_json", "[]") or "[]")
                d["source_pages"] = json.loads(d.pop("source_pages_json", "{}") or "{}")
                d["audit_flags"] = json.loads(d.pop("audit_flags_json", "[]") or "[]")
                items.append(d)

            return {
                "years": [r["year"] for r in year_rows],
                "venues": [r["venue"] for r in venue_rows],
                "active_year": year,
                "active_venue": venue or "ALL",
                "total": len(items),
                "items": items,
            }

    def extract_doc_metadata(
        self, pdf_path: Path, pages: List[ParsedPage]
    ) -> Dict[str, Any]:
        return extract_paper_metadata(pdf_path, pages)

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
        ensure_papers_schema(sqlite_store)
        return await extract_and_save_paper_record(
            doc_id=doc_id,
            pages=pages,
            metadata=metadata,
            sqlite_store=sqlite_store,
            llm_client=llm_client,
            skip_structured=skip_structured,
        )
