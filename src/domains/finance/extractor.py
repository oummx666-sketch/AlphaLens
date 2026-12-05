# -*- coding: utf-8 -*-
"""多期财务指标自动抽取流水线：规则表格优先 + 数量级门控 + LLM JSON 兜底。

设计原则：
1. 彻底移除手工 OVERRIDE，面向任意新公司与任意报告期自动运行。
2. 以 (stock_code, period) 为联合主键，天然支持 2024A / 2025A / 2026Q3 等多期对比。
3. 金额统一换算为「亿元」，比率字段（roe / eps / *_yoy）绝不随报表单位缩放。
4. 任何字段无法抽取或未通过合理性门控时，严格留 NULL，绝不写 0 凑数。
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.core.ingestion.models import ParsedPage, ParsedTable
from src.core.llm import LLMClient
from src.core.storage import SQLiteStore

# 单位到「亿元」的乘数：元 -> 1e-8 亿，千元 -> 1e-5 亿，万元 -> 1e-4 亿，百万元 -> 1e-2 亿
_UNIT_SCALE_TO_YI: List[Tuple[str, float]] = [
    ("亿元", 1.0),
    ("億元", 1.0),
    ("百万元", 1e-2),
    ("百萬元", 1e-2),
    ("千万元", 1e-1),
    ("萬元", 1e-4),
    ("万元", 1e-4),
    ("千元", 1e-5),
    ("元", 1e-8),
]

_METRIC_KEYS = (
    "revenue_yi",
    "revenue_yoy",
    "net_profit_yi",
    "net_profit_yoy",
    "deducted_profit_yi",
    "cashflow_yi",
    "total_assets_yi",
    "roe",
    "eps",
)

# 规则匹配指标行：(目标金额字段, 同比字段或None, 关键词元组, 是否比率字段)
_ROW_RULES: List[Tuple[str, Optional[str], Tuple[str, ...], bool]] = [
    (
        "revenue_yi",
        "revenue_yoy",
        ("营业总收入", "營業總收入", "营业收入", "營業收入"),
        False,
    ),
    (
        "net_profit_yi",
        "net_profit_yoy",
        (
            "归属于上市公司股东的净利润",
            "歸屬於上市公司股東的淨利潤",
            "归属于母公司股东的净利润",
            "歸屬於母公司股東的淨利潤",
            "归属于本行股东的净利润",
            "归属于挂牌公司股东的净利润",
        ),
        False,
    ),
    (
        "deducted_profit_yi",
        None,
        (
            "扣除非经常性损益后的净利润",
            "扣除非經常性損益後的淨利潤",
            "扣除非经常性损益的净利润",
            "扣除非經常性損益的淨利潤",
            "扣除非经常性损益后归属于",
            "扣除非經常性損益後歸屬於",
        ),
        False,
    ),
    (
        "cashflow_yi",
        None,
        ("经营活动产生的现金流量净额", "經營活動產生的現金流量淨額"),
        False,
    ),
    (
        "total_assets_yi",
        None,
        ("总资产", "總資產", "资产总额", "資產總額", "资产总计", "資產總計"),
        False,
    ),
    (
        "roe",
        None,
        ("加权平均净资产收益率", "加權平均淨資產收益率", "加權平均權益回報率"),
        True,
    ),
    (
        "eps",
        None,
        ("基本每股收益", "基本每股盈利"),
        True,
    ),
]


class StructuredFinancialMetrics(BaseModel):
    """LLM 兜底抽取时的严格 JSON Schema。"""

    revenue_yi: Optional[float] = Field(default=None, description="营业收入（亿元），累计值")
    revenue_yoy: Optional[float] = Field(default=None, description="营业收入同比增速（%，如 12.34 表示 12.34%）")
    net_profit_yi: Optional[float] = Field(default=None, description="归属于上市公司/母公司股东的净利润（亿元），亏损为负")
    net_profit_yoy: Optional[float] = Field(default=None, description="归母净利润同比增速（%）")
    deducted_profit_yi: Optional[float] = Field(default=None, description="扣非归母净利润（亿元）")
    cashflow_yi: Optional[float] = Field(default=None, description="经营活动产生的现金流量净额（亿元）")
    total_assets_yi: Optional[float] = Field(default=None, description="期末总资产/资产总额（亿元）")
    roe: Optional[float] = Field(default=None, description="加权平均净资产收益率 ROE（%）")
    eps: Optional[float] = Field(default=None, description="基本每股收益 EPS（元/股）")


def ensure_finance_schema(sqlite_store: SQLiteStore) -> None:
    with sqlite_store.lock:
        sqlite_store.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS financial_metrics (
                stock_code TEXT NOT NULL,
                period TEXT NOT NULL,
                company_name TEXT NOT NULL,
                report_type TEXT NOT NULL DEFAULT 'UNKNOWN',
                revenue_yi REAL,
                revenue_yoy REAL,
                net_profit_yi REAL,
                net_profit_yoy REAL,
                deducted_profit_yi REAL,
                cashflow_yi REAL,
                total_assets_yi REAL,
                roe REAL,
                eps REAL,
                extraction_source TEXT NOT NULL DEFAULT 'rule',
                source_doc_id TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (stock_code, period)
            );
            """
        )
        sqlite_store.conn.commit()


def _parse_numeric(cell: str) -> Optional[float]:
    if not cell:
        return None
    s = str(cell).strip()
    if s in ("-", "--", "—", "——", "/", "N/A", "不适用", "不適用"):
        return None
    s = s.translate(str.maketrans("０１２３４５６７８９，．－％（）", "0123456789,.-%()"))
    # 剔除「增加1.98个百分点」这类文本干扰
    if re.search(r"个百分点|百分点", s):
        return None
    s = s.replace("%", "").strip()
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = s.replace(",", "").replace(" ", "")
    try:
        val = float(s)
    except ValueError:
        return None
    return -abs(val) if neg else val


def _detect_unit_scale(text: str, default_scale: float = 1e-8) -> float:
    for unit_kw, scale in _UNIT_SCALE_TO_YI:
        if unit_kw in text:
            return scale
    return default_scale


_HEADER_MARKER_RE = re.compile(
    r"(年初至报告期末|年初至報告期末|本报告期|本報告期|报告期末|報告期末|上年度末|上年末|"
    r"上年同期|比上年|同比增减|增减变动|1\s*[-－~]?\s*9\s*月|7\s*[-－~]?\s*9\s*月|"
    r"9\s*月\s*30\s*日|12\s*月\s*31\s*日|20\d{2}\s*年末|20\d{2}\s*年)"
)

_QUARTERLY_SPLIT_RE = re.compile(r"(第一季度|第二季度|1-3月份|4-6月份|7-9月份|10-12月份)")


def _is_sub_header_row(row: List[str]) -> bool:
    """判断行是否为表头折行或表内分段子表头。"""
    joined = " ".join(c for c in row if c)
    if not _HEADER_MARKER_RE.search(joined):
        return False
    first = (row[0] or "").strip() if row else ""
    if first and any(kw in first for _, _, kws, _ in _ROW_RULES for kw in kws):
        return False
    return True


def _compact_header_labels(header_rows: List[List[str]]) -> List[str]:
    """将多行子表头按列合并并压缩稀疏空列，返回对齐数据列的语义标签列表。"""
    if not header_rows:
        return []
    max_cols = max(len(r) for r in header_rows)
    col_texts: List[str] = []
    for c_idx in range(1, max_cols):
        parts = []
        for r in header_rows:
            if c_idx < len(r):
                cell = r[c_idx].strip()
                if cell and "人民币" not in cell and "人民幣" not in cell and cell != "报告期":
                    parts.append(cell)
        merged = " ".join(parts).strip()
        if merged:
            col_texts.append(merged)
    return col_texts


def _extract_target_year(period: str) -> Optional[int]:
    m = re.match(r"^(20\d{2})", (period or "").strip())
    return int(m.group(1)) if m else None


def _choose_target_indices(
    compact_headers: List[str],
    report_type: str,
    is_point_in_time: bool,
    period: str = "UNKNOWN",
) -> Tuple[Optional[int], Optional[int]]:
    """从压缩后的非空语义表头中选择 (主数值列位置, 同比列位置)。找不到返回 None，宁缺毋滥。"""
    if not compact_headers:
        return None, None

    target_year = _extract_target_year(period)

    def _is_yoy(h: str) -> bool:
        return any(k in h for k in ("同比", "增减", "增減", "变动", "變動", "上年同期"))

    def _is_prior(h: str) -> bool:
        if any(k in h for k in ("上年", "上年末", "上年度末")):
            return True
        if target_year is not None:
            years = [int(y) for y in re.findall(r"(20\d{2})", h)]
            if years and all(y < target_year for y in years):
                return True
        return False

    val_idx: Optional[int] = None
    if is_point_in_time:
        pit_keys = ["本报告期末", "报告期末", "報告期末", "9月30日", "9 月 30 日"]
        if target_year is not None:
            pit_keys.insert(0, f"{target_year}年末")
            pit_keys.insert(1, f"{target_year} 年末")
        for idx, h in enumerate(compact_headers):
            if _is_yoy(h) or _is_prior(h):
                continue
            if any(k in h for k in pit_keys):
                val_idx = idx
                break
    elif report_type == "Q3":
        for idx, h in enumerate(compact_headers):
            if _is_yoy(h) or _is_prior(h):
                continue
            if any(k in h for k in ("年初至报告期末", "年初至報告期末", "前三季度")) or re.search(
                r"(?:^|\D)1\s*[-－~]?\s*9\s*月", h
            ):
                val_idx = idx
                break
    elif report_type == "A":
        a_keys = ["本报告期", "本報告期", "本年", "期末"]
        if target_year is not None:
            a_keys.insert(0, f"{target_year}年")
            a_keys.insert(1, f"{target_year} 年")
        for idx, h in enumerate(compact_headers):
            if _is_yoy(h) or _is_prior(h):
                continue
            if any(k in h for k in a_keys):
                val_idx = idx
                break

    if val_idx is None:
        non_yoy_non_prior = [
            idx
            for idx, h in enumerate(compact_headers)
            if not _is_yoy(h) and not _is_prior(h)
        ]
        # 若表头含单季 7-9 月或季度拆分词，不做模糊回退，防止误取单季列
        if non_yoy_non_prior and not any(
            re.search(r"7\s*[-－~]?\s*9\s*月", h) for h in compact_headers
        ):
            val_idx = non_yoy_non_prior[0]

    if val_idx is None:
        return None, None

    yoy_idx: Optional[int] = None
    if val_idx + 1 < len(compact_headers) and _is_yoy(compact_headers[val_idx + 1]):
        yoy_idx = val_idx + 1

    return val_idx, yoy_idx


def _passes_gate(field: str, value: Optional[float]) -> bool:
    """数量级与金融常识门控，拦截错列、漏乘单位或幻觉数字。"""
    if value is None:
        return False
    if field in ("revenue_yi", "total_assets_yi"):
        return 0.01 <= value <= 1_000_000.0
    if field in ("net_profit_yi", "deducted_profit_yi", "cashflow_yi"):
        return -100_000.0 <= value <= 500_000.0
    if field in ("revenue_yoy", "net_profit_yoy"):
        return -1000.0 <= value <= 5000.0
    if field == "roe":
        return -500.0 <= value <= 500.0
    if field == "eps":
        return -100.0 <= value <= 500.0
    return True


def _sanitize_metrics(raw: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    cleaned: Dict[str, Optional[float]] = {}
    for k in _METRIC_KEYS:
        val = raw.get(k)
        if val is not None and _passes_gate(k, float(val)):
            cleaned[k] = round(float(val), 4 if k == "eps" else 2)
        else:
            cleaned[k] = None
    # 跨字段常识门控：若营收远小于正常正净利润，几乎必为非主表/单位误取，置空交由兜底
    rev = cleaned.get("revenue_yi")
    np_ = cleaned.get("net_profit_yi")
    if rev is not None and np_ is not None and np_ > 10.0 and rev < np_ * 0.2:
        cleaned["revenue_yi"] = None
    return cleaned


def _is_quarterly_split_table(tbl: ParsedTable) -> bool:
    header_text = " ".join(tbl.headers) + " " + " ".join(
        " ".join(r) for r in tbl.rows[:2]
    )
    return bool(_QUARTERLY_SPLIT_RE.search(header_text))


def extract_metrics_by_rules(
    pages: List[ParsedPage],
    report_type: str,
    period: str = "UNKNOWN",
) -> Dict[str, Optional[float]]:
    """从前 8 页的财务主要指标表格中规则抽取关键数值（支持多行折行表头、表内子表头与动态年份）。"""
    found: Dict[str, Optional[float]] = {k: None for k in _METRIC_KEYS}
    primary_tables: List[ParsedTable] = []
    fallback_tables: List[ParsedTable] = []

    for p in pages[:8]:
        for t in p.tables:
            if _is_quarterly_split_table(t):
                continue
            if "股" in (t.unit or "") and "元" not in (t.unit or ""):
                continue
            is_primary_name = any(
                k in t.table_name for k in ("主要会计数据", "主要财务", "会计数据和财务指标")
            )
            has_core_row = any(
                "营业收入" in " ".join(r) or "營業收入" in " ".join(r)
                for r in t.rows[:8]
            )
            if is_primary_name:
                primary_tables.append(t)
            elif has_core_row and "变动" not in " ".join(t.headers):
                fallback_tables.append(t)

    candidate_tables = primary_tables if primary_tables else fallback_tables

    for tbl in candidate_tables:
        table_scale = _detect_unit_scale(tbl.unit)
        header_buf: List[List[str]] = [tbl.headers] if tbl.headers else []
        compact_headers = _compact_header_labels(header_buf)
        seen_data_row = False

        for row in tbl.rows:
            if not row:
                continue
            if _is_sub_header_row(row):
                if not seen_data_row:
                    # 开局数据行之前出现的表头延续行（如换行折下的「期增减/上年同期增减」），必须追加而非覆盖
                    header_buf.append(row)
                else:
                    header_buf = [row]
                    seen_data_row = False
                new_compact = _compact_header_labels(header_buf)
                if new_compact:
                    compact_headers = new_compact
                continue

            seen_data_row = True
            label = re.sub(r"\s+", "", row[0])
            row_scale = _detect_unit_scale(label, default_scale=table_scale)
            data_cells = [c.strip() for c in row[1:] if c.strip()]

            for field, yoy_field, keywords, is_ratio in _ROW_RULES:
                if not any(kw in label for kw in keywords):
                    continue
                is_pit = field == "total_assets_yi"
                val_idx, yoy_idx = _choose_target_indices(
                    compact_headers, report_type, is_point_in_time=is_pit, period=period
                )
                if found[field] is None and val_idx is not None and val_idx < len(data_cells):
                    num = _parse_numeric(data_cells[val_idx])
                    if num is not None:
                        scaled = num if is_ratio else (num * row_scale)
                        if _passes_gate(field, scaled):
                            found[field] = scaled
                if (
                    yoy_field
                    and found[yoy_field] is None
                    and yoy_idx is not None
                    and yoy_idx < len(data_cells)
                ):
                    yoy = _parse_numeric(data_cells[yoy_idx])
                    if yoy is not None and _passes_gate(yoy_field, yoy):
                        found[yoy_field] = yoy

    return _sanitize_metrics(found)


async def extract_and_save_financial_metrics(
    *,
    doc_id: str,
    pages: List[ParsedPage],
    metadata: Dict[str, Any],
    sqlite_store: SQLiteStore,
    llm_client: Optional[LLMClient] = None,
    skip_structured: bool = False,
) -> Dict[str, Any]:
    """执行规则优先 + LLM Structured Outputs 兜底抽取并落库 financial_metrics。"""
    ensure_finance_schema(sqlite_store)
    stock_code = str(metadata.get("stock_code") or "").strip()
    period = str(metadata.get("period") or "UNKNOWN").strip()
    company_name = str(metadata.get("company_name") or stock_code).strip()
    report_type = str(metadata.get("report_type") or "UNKNOWN").strip()

    if not stock_code or period == "UNKNOWN":
        return {"status": "skipped", "reason": "missing_stock_code_or_period"}

    rule_metrics = extract_metrics_by_rules(pages, report_type, period=period)
    source_tag = "rule"

    core_fields = (
        "revenue_yi",
        "net_profit_yi",
        "deducted_profit_yi",
        "cashflow_yi",
        "total_assets_yi",
        "roe",
        "eps",
    )
    missing = [k for k in core_fields if rule_metrics.get(k) is None]

    if missing and llm_client is not None and not skip_structured:
        # 优先从前 18 页筛选包含「主要会计数据/营业收入」的核心页（年报前 4 页常为封面与目录）
        key_pages = [
            p
            for p in pages[:18]
            if any(
                kw in (p.raw_text or "")
                for kw in (
                    "主要会计数据",
                    "主要财务数据",
                    "主要财务指标",
                    "主要會計數據",
                    "营业收入",
                    "營業收入",
                )
            )
        ][:5]
        target_pages = key_pages if key_pages else pages[:4]
        snippets: List[str] = []
        for p in target_pages:
            snippets.append(f"=== 第{p.page_num}页 ===")
            for t in p.tables:
                snippets.extend(t.to_markdown_chunks(max_chars=1600))
            if p.raw_text:
                snippets.append(p.raw_text[:2200])
        context = "\n".join(snippets)[:11000]

        prompt = (
            f"请从下面「{company_name}({stock_code}) {period}」财报前几页原文与表格中，"
            f"抽取核心财务指标。\n"
            f"规则：\n"
            f"1. 所有金额统一换算成【亿元】（注意检查表头单位是元、千元、万元还是百万元！）。\n"
            f"2. 三季报取「年初至报告期末」累计值，不要取单季值；年报取本报告期/年末值。\n"
            f"3. 括号里的数字（如 (2,006.90)）表示负数。\n"
            f"4. 原文未披露绝对额（例如只写了同比）的字段必须填 null，严禁估算或填 0。\n"
            f"5. 重点补全缺失字段：{', '.join(missing)}。\n\n"
            f"【财报资料】\n{context}"
        )
        try:
            llm_parsed, _ = await llm_client.structured_output(
                [{"role": "user", "content": prompt}],
                StructuredFinancialMetrics,
                temperature=0.0,
            )
            llm_dict = _sanitize_metrics(llm_parsed.model_dump())
            had_rule_before = any(rule_metrics.get(k) is not None for k in _METRIC_KEYS)
            filled_by_llm = 0
            for k in _METRIC_KEYS:
                if rule_metrics.get(k) is None and llm_dict.get(k) is not None:
                    rule_metrics[k] = llm_dict[k]
                    filled_by_llm += 1
            if filled_by_llm > 0:
                source_tag = "rule+llm" if had_rule_before else "llm"
        except Exception:
            # LLM 兜底失败不阻断整体入库流程，保留规则抽取结果
            pass

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite_store.lock:
        sqlite_store.conn.execute(
            """
            INSERT INTO financial_metrics (
                stock_code, period, company_name, report_type,
                revenue_yi, revenue_yoy, net_profit_yi, net_profit_yoy,
                deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps,
                extraction_source, source_doc_id, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(stock_code, period) DO UPDATE SET
                company_name = excluded.company_name,
                report_type = excluded.report_type,
                revenue_yi = excluded.revenue_yi,
                revenue_yoy = excluded.revenue_yoy,
                net_profit_yi = excluded.net_profit_yi,
                net_profit_yoy = excluded.net_profit_yoy,
                deducted_profit_yi = excluded.deducted_profit_yi,
                cashflow_yi = excluded.cashflow_yi,
                total_assets_yi = excluded.total_assets_yi,
                roe = excluded.roe,
                eps = excluded.eps,
                extraction_source = excluded.extraction_source,
                source_doc_id = excluded.source_doc_id,
                updated_at = excluded.updated_at
            """,
            (
                stock_code,
                period,
                company_name,
                report_type,
                rule_metrics["revenue_yi"],
                rule_metrics["revenue_yoy"],
                rule_metrics["net_profit_yi"],
                rule_metrics["net_profit_yoy"],
                rule_metrics["deducted_profit_yi"],
                rule_metrics["cashflow_yi"],
                rule_metrics["total_assets_yi"],
                rule_metrics["roe"],
                rule_metrics["eps"],
                source_tag,
                doc_id,
                now,
            ),
        )
        sqlite_store.conn.commit()
    return {
        "status": "saved",
        "stock_code": stock_code,
        "period": period,
        "company_name": company_name,
        "extraction_source": source_tag,
        "metrics": rule_metrics,
    }
