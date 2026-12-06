# -*- coding: utf-8 -*-
"""金融财报领域插件实现（完全自包含：词典、解析规则、SQL/计算工具、元数据路由与专属看板 API）。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import Query

from src.core.agent.tools import ToolSpec
from src.core.domain import DomainPlugin
from src.core.ingestion.models import ParsedPage, TableRuleSet
from src.core.llm import LLMClient
from src.core.retrieval import HybridRetriever
from src.core.storage import SQLiteStore

from .calc_tool import build_calculator_tool
from .extractor import ensure_finance_schema, extract_and_save_financial_metrics
from .metadata import FINANCE_TABLE_RULES, KNOWN_SHORT_NAMES, extract_finance_metadata
from .sql_tool import build_sql_tool

FINANCE_SYSTEM_PROMPT_ADDON = """【金融财报领域分析准则】
1. 跨公司排名、筛选（如亏损名单）、汇总统计，或查询某公司单一/多期核心财务指标（营收、归母净利、扣非、现金流、总资产、ROE、EPS），优先调用 `query_financial_sql`。
2. 涉及任何数值计算（净利率、同比差值、占比、倍数等），严禁心算，必须调用 `python_calculator`。
3. 查询财报正文细节、主要风险、主营业务、管理层讨论、前十大股东、附注说明时，调用 `rag_search`；已知目标公司股票代码或报告期（如 '2025A'、'2026Q3'）时，尽量在 `filters` 中精确过滤以提高召回精度；如不确定库内有哪些公司或报告期，先调 `list_documents` 或 `query_financial_sql`。
4. 回答中所有金额需标明单位（亿元/元），并注明对应公司、报告期与原文页码（或 SQL/计算过程）；表中为 NULL 或检索未命中时明确说明未披露。"""

_STOCK_CODE_RE = re.compile(r"(?<!\d)((?:00|30|60|68)\d{4})(?!\d)")
_PERIOD_EXPLICIT_RE = re.compile(r"\b(20\d{2})(A|Q3|H1|Q1)\b", re.IGNORECASE)
_PERIOD_CN_RULES = (
    (re.compile(r"(20\d{2})\s*年?\s*(?:度)?(?:年报|年度报告|全年)"), "A"),
    (re.compile(r"(20\d{2})\s*年?\s*(?:第三季度|三季报|前三季度|Q3)"), "Q3"),
    (re.compile(r"(20\d{2})\s*年?\s*(?:半年度|半年报|中报|H1)"), "H1"),
    (re.compile(r"(20\d{2})\s*年?\s*(?:第一季度|一季报|Q1)"), "Q1"),
)


def _extract_finance_query_filters(
    query: str, sqlite_store: SQLiteStore
) -> Dict[str, Any]:
    """从自然语言金融问句中确定性识别单目标 stock_code 与 period。

    若问句同时涉及多家公司或多报告期对比，则不加单值过滤，避免误杀另一对比目标。
    """
    q = (query or "").strip()
    if not q:
        return {}

    # 1. 动态收集库内已入库公司（外加常见简称别名），零固定公司集合限制
    name_to_code: Dict[str, str] = {}
    for code, short_name in KNOWN_SHORT_NAMES.items():
        name_to_code[short_name] = code
    try:
        for doc in sqlite_store.list_documents(only_indexed=True, domain="finance"):
            meta = doc.get("metadata") or {}
            sc = str(meta.get("stock_code") or "").strip()
            cn = str(meta.get("company_name") or "").strip()
            if sc and cn:
                name_to_code[cn] = sc
                short_cn = cn.replace("股份", "").replace("集团", "")
                if len(short_cn) >= 2:
                    name_to_code.setdefault(short_cn, sc)
    except Exception:
        pass

    matched_codes: set[str] = set(_STOCK_CODE_RE.findall(q))
    # 按名称长度降序匹配，避免短名误匹配
    for cname in sorted(name_to_code.keys(), key=len, reverse=True):
        if len(cname) >= 2 and cname in q:
            matched_codes.add(name_to_code[cname])

    # 2. 识别报告期（仅在命中唯一报告期时过滤）
    matched_periods: set[str] = set()
    for m in _PERIOD_EXPLICIT_RE.finditer(q):
        matched_periods.add(f"{m.group(1)}{m.group(2).upper()}")
    for pat, suffix in _PERIOD_CN_RULES:
        for m in pat.finditer(q):
            matched_periods.add(f"{m.group(1)}{suffix}")

    filters: Dict[str, Any] = {}
    if len(matched_codes) == 1:
        filters["stock_code"] = next(iter(matched_codes))
    if len(matched_periods) == 1:
        filters["period"] = next(iter(matched_periods))
    return filters


class FinancePlugin(DomainPlugin):
    """面向 A 股上市公司定期报告的可插拔领域插件。"""

    @property
    def name(self) -> str:
        return "finance"

    @property
    def description(self) -> str:
        return "A 股上市公司多期财报分析插件（表格保真、多期指标落表、只读 SQL 与安全计算）"

    def ensure_schema(self, sqlite_store: SQLiteStore) -> None:
        ensure_finance_schema(sqlite_store)

    def get_user_dict_paths(self) -> List[Path]:
        dict_path = Path(__file__).resolve().parent / "finance_dict.txt"
        return [dict_path] if dict_path.exists() else []

    def get_table_rules(self) -> Optional[TableRuleSet]:
        return FINANCE_TABLE_RULES

    def get_filter_hint(self) -> str:
        return (
            "可选元数据精确过滤条件字典，例如按股票代码和报告期过滤："
            '{"stock_code": "600519", "period": "2025A"}'
        )

    def get_list_documents_hint(self) -> str:
        return (
            "列出当前知识库中所有已入库的财报清单、页数和元数据（如股票代码、公司名、报告期），"
            "用于确认数据覆盖范围。"
        )

    def extract_query_filters(
        self, query: str, sqlite_store: SQLiteStore
    ) -> Dict[str, Any]:
        return _extract_finance_query_filters(query, sqlite_store)

    def get_tools(
        self,
        sqlite_store: SQLiteStore,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ) -> List[ToolSpec]:
        from src.core.config import get_settings

        ensure_finance_schema(sqlite_store)
        timeout_sec = float(get_settings().sql_query_timeout_seconds)
        return [
            build_sql_tool(sqlite_store, timeout_seconds=timeout_sec),
            build_calculator_tool(),
        ]

    def get_system_prompt_addon(self) -> str:
        return FINANCE_SYSTEM_PROMPT_ADDON

    def register_routes(
        self, app: Any, get_container: Callable[[], Any]
    ) -> None:
        """动态注册金融领域专属 API（/api/finance/metrics），通用底座零感知。"""

        @app.get("/api/finance/metrics")
        async def get_finance_metrics(
            period: Optional[str] = Query(
                default=None, description="按报告期过滤，如 2026Q3 或 2025A"
            ),
        ) -> Dict[str, Any]:
            c = get_container()
            ensure_finance_schema(c.sqlite_store)
            with c.sqlite_store.lock:
                periods_rows = c.sqlite_store.conn.execute(
                    "SELECT DISTINCT period FROM financial_metrics ORDER BY period DESC"
                ).fetchall()
                periods = [r["period"] for r in periods_rows]

                if period and period != "ALL":
                    rows = c.sqlite_store.conn.execute(
                        """
                        SELECT stock_code, period, company_name, report_type,
                               revenue_yi, revenue_yoy, net_profit_yi, net_profit_yoy,
                               deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps,
                               extraction_source, source_pages_json, audit_flags_json, updated_at
                        FROM financial_metrics
                        WHERE period = ?
                        ORDER BY revenue_yi DESC NULLS LAST
                        """,
                        (period,),
                    ).fetchall()
                else:
                    rows = c.sqlite_store.conn.execute(
                        """
                        SELECT stock_code, period, company_name, report_type,
                               revenue_yi, revenue_yoy, net_profit_yi, net_profit_yoy,
                               deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps,
                               extraction_source, source_pages_json, audit_flags_json, updated_at
                        FROM financial_metrics
                        ORDER BY period DESC, revenue_yi DESC NULLS LAST
                        """
                    ).fetchall()

            items: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["source_pages"] = json.loads(d.pop("source_pages_json", "{}") or "{}")
                d["audit_flags"] = json.loads(d.pop("audit_flags_json", "[]") or "[]")
                rev = d.get("revenue_yi")
                np_ = d.get("net_profit_yi")
                if rev is not None and np_ is not None and rev > 0:
                    d["net_margin_pct"] = round(np_ * 100.0 / rev, 2)
                else:
                    d["net_margin_pct"] = None
                items.append(d)

            return {
                "periods": periods,
                "active_period": period or "ALL",
                "total": len(items),
                "items": items,
            }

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

    def on_document_deleted(
        self, doc_id: str, sqlite_store: SQLiteStore
    ) -> None:
        ensure_finance_schema(sqlite_store)
        with sqlite_store.lock:
            sqlite_store.conn.execute(
                "DELETE FROM financial_metrics WHERE source_doc_id = ?", (doc_id,)
            )
            sqlite_store.conn.commit()
