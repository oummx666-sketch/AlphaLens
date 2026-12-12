# -*- coding: utf-8 -*-
"""多期财务指标自动抽取流水线：规则表格优先 + 跨字段勾稽 + 原文回溯校验 + LLM JSON 兜底。

设计原则：
1. 彻底移除手工 OVERRIDE，面向任意新公司与任意报告期自动运行。
2. 以 (stock_code, period) 为联合主键，天然支持 2024A / 2025A / 2026Q3 等多期对比。
3. 金额统一换算为「亿元」，比率字段（roe / eps / *_yoy）绝不随报表单位缩放。
4. 任何字段无法抽取或未通过勾稽/原文回溯门控时，严格留 NULL，绝不写 0 凑数。
5. 全字段记录来源页码、原始字符串证据与勾稽告警标记，形成完整审计链。
"""
from __future__ import annotations

import json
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

_RATIO_FIELDS = frozenset({"revenue_yoy", "net_profit_yoy", "roe", "eps"})
_MONETARY_FIELDS = frozenset(
    {"revenue_yi", "net_profit_yi", "deducted_profit_yi", "cashflow_yi", "total_assets_yi"}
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
            "歸屬於本行股東的淨利潤",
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
        ("加权平均净资产收益率", "加權平均淨資產收益率", "加權平均權益回報率", "加权平均权益回报率"),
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
    """初始化并平滑迁移 financial_metrics 表（补齐溯源页码、原始证据与勾稽告警列）。"""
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
                source_pages_json TEXT NOT NULL DEFAULT '{}',
                raw_evidence_json TEXT NOT NULL DEFAULT '{}',
                audit_flags_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (stock_code, period)
            );
            """
        )
        existing_cols = {
            row["name"]
            for row in sqlite_store.conn.execute(
                "PRAGMA table_info(financial_metrics)"
            ).fetchall()
        }
        migrations = (
            ("source_pages_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("raw_evidence_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("audit_flags_json", "TEXT NOT NULL DEFAULT '[]'"),
        )
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                sqlite_store.conn.execute(
                    f"ALTER TABLE financial_metrics ADD COLUMN {col_name} {col_def}"
                )
        sqlite_store.conn.commit()


def _parse_numeric(cell: str) -> Optional[float]:
    if not cell:
        return None
    s = str(cell).strip()
    if s in ("-", "--", "—", "——", "/", "N/A", "不适用", "不適用"):
        return None
    s = s.translate(str.maketrans("０１２３４５６７８９，．－％（）", "0123456789,.-%()"))
    if re.search(r"个百分点|百分点|個百分點|百分點", s):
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


def _detect_unit_info(text: str, default_scale: float = 1e-8) -> Tuple[float, str]:
    for unit_kw, scale in _UNIT_SCALE_TO_YI:
        if unit_kw in (text or ""):
            return scale, unit_kw
    default_label = {
        1.0: "亿元",
        1e-2: "百万元",
        1e-4: "万元",
        1e-5: "千元",
        1e-8: "元",
    }.get(default_scale, "元")
    return default_scale, default_label


def _detect_unit_scale(text: str, default_scale: float = 1e-8) -> float:
    return _detect_unit_info(text, default_scale=default_scale)[0]


_HEADER_MARKER_RE = re.compile(
    r"(年初至报告期末|年初至報告期末|本报告期|本報告期|报告期末|報告期末|上年度末|上年末|"
    r"上年同期|比上年|同比增减|同比增減|增减变动|增減變動|增减幅度|增減幅度|"
    r"调整前|调整后|調整前|調整後|九个月|九個月|"
    r"1\s*[-－~～至\s]\s*9\s*月|7\s*[-－~～至\s]\s*9\s*月|19月|79月|"
    r"9\s*月\s*30\s*日|12\s*月\s*31\s*日|20\d{2}\s*年末|20\d{2}\s*年)"
)

_QUARTERLY_SPLIT_RE = re.compile(r"(第一季度|第二季度|1-3月份|4-6月份|7-9月份|10-12月份)")

_CUMULATIVE_Q3_RE = re.compile(
    r"(年初至报告期末|年初至報告期末|前三季度|本报告期累计|本報告期累計|"
    r"年初至本报告期末|截至.*9\s*月\s*30\s*日止九[个個]月|"
    r"(?:^|\D)1\s*[-－~～至\s]\s*9\s*月|(?:^|\D)19月)"
)

_SINGLE_Q3_RE = re.compile(
    r"(7\s*[-－~～至\s]\s*9\s*月|79月|第三季度|本报告期（7[-－~～至]9月）|本报告期\(7[-－~～至]9月\))"
)

_YOY_HEADER_RE = re.compile(
    r"(同比|增减|增減|变动|變動|幅度|比上年|上年同期|%)"
)


def _is_sub_header_row(row: List[str]) -> bool:
    """判断行是否为表头折行、多级子表头（如调整前/调整后）或表内分段子表头。"""
    joined = " ".join(c for c in row if c)
    if not _HEADER_MARKER_RE.search(joined):
        return False
    first = (row[0] or "").strip() if row else ""
    if first and any(kw in first for _, _, kws, _ in _ROW_RULES for kw in kws):
        return False
    return True


def _build_aligned_header_labels(header_rows: List[List[str]]) -> Tuple[List[str], List[str]]:
    """合并多行/多级表头，返回 (按原始列对齐的表头列表, 去空压缩后的表头列表)。

    处理「调整前 / 调整后」跨列合并表头：当下一行在某列出现子标签（如调整前/调整后），
    而上一行该列为空时，向左继承上一行最近的父级分组标题（如「上年同期」），防止列偏移误判。
    """
    if not header_rows:
        return [], []
    max_cols = max(len(r) for r in header_rows)
    if max_cols <= 1:
        return [], []

    grid: List[List[str]] = [
        [(r[c].strip() if c < len(r) else "") for c in range(max_cols)]
        for r in header_rows
    ]

    for r_idx in range(len(grid) - 1):
        last_group = ""
        for c_idx in range(1, max_cols):
            cell = grid[r_idx][c_idx]
            if cell and "人民币" not in cell and "人民幣" not in cell and cell not in ("报告期", "報告期", "项目", "項目"):
                last_group = cell
            elif not cell and last_group:
                has_child = any(
                    bool(grid[sub_r][c_idx]) for sub_r in range(r_idx + 1, len(grid))
                )
                if has_child:
                    grid[r_idx][c_idx] = last_group

    aligned: List[str] = []
    compact: List[str] = []
    for c_idx in range(1, max_cols):
        parts: List[str] = []
        for r in grid:
            cell = r[c_idx]
            if cell and "人民币" not in cell and "人民幣" not in cell and cell not in ("报告期", "報告期", "项目", "項目"):
                if not parts or parts[-1] != cell:
                    parts.append(cell)
        merged = " ".join(parts).strip()
        aligned.append(merged)
        if merged:
            compact.append(merged)
    return aligned, compact


def _extract_target_year(period: str) -> Optional[int]:
    m = re.match(r"^(20\d{2})", (period or "").strip())
    return int(m.group(1)) if m else None


def _choose_target_indices(
    headers: List[str],
    report_type: str,
    is_point_in_time: bool,
    period: str = "UNKNOWN",
) -> Tuple[Optional[int], Optional[int]]:
    """从表头列表中选择 (主数值列位置, 同比列位置)。找不到返回 None，宁缺毋滥。"""
    if not headers:
        return None, None

    target_year = _extract_target_year(period)

    def _is_yoy(h: str) -> bool:
        return bool(_YOY_HEADER_RE.search(h))

    def _is_prior(h: str) -> bool:
        if any(k in h for k in ("上年", "上年末", "上年度末", "调整前", "調整前")):
            return True
        if target_year is not None:
            years = [int(y) for y in re.findall(r"(20\d{2})", h)]
            if years and all(y < target_year for y in years):
                return True
        return False

    def _is_single_q3(h: str) -> bool:
        if _CUMULATIVE_Q3_RE.search(h):
            return False
        if _SINGLE_Q3_RE.search(h):
            return True
        if report_type == "Q3" and any(k in h for k in ("本报告期", "本報告期")):
            return True
        return False

    val_idx: Optional[int] = None
    if is_point_in_time:
        pit_keys = ["本报告期末", "报告期末", "報告期末", "9月30日", "9 月 30 日"]
        if target_year is not None:
            pit_keys.insert(0, f"{target_year}年末")
            pit_keys.insert(1, f"{target_year} 年末")
        for idx, h in enumerate(headers):
            if not h or _is_yoy(h) or _is_prior(h):
                continue
            if any(k in h for k in pit_keys):
                val_idx = idx
                break
    elif report_type == "Q3":
        for idx, h in enumerate(headers):
            if not h or _is_yoy(h) or _is_prior(h):
                continue
            if _CUMULATIVE_Q3_RE.search(h):
                val_idx = idx
                break
    elif report_type == "A":
        a_keys = ["本报告期", "本報告期", "本年", "期末"]
        if target_year is not None:
            a_keys.insert(0, f"{target_year}年")
            a_keys.insert(1, f"{target_year} 年")
        for idx, h in enumerate(headers):
            if not h or _is_yoy(h) or _is_prior(h):
                continue
            if any(k in h for k in a_keys):
                val_idx = idx
                break

    if val_idx is None:
        non_yoy_non_prior = [
            idx
            for idx, h in enumerate(headers)
            if h and not _is_yoy(h) and not _is_prior(h) and not _is_single_q3(h)
        ]
        has_single_q3 = any(_SINGLE_Q3_RE.search(h) for h in headers if h)
        if non_yoy_non_prior and not (report_type == "Q3" and has_single_q3):
            val_idx = non_yoy_non_prior[0]

    if val_idx is None:
        return None, None

    yoy_idx: Optional[int] = None
    for probe in range(val_idx + 1, min(len(headers), val_idx + 4)):
        h = headers[probe]
        if not h:
            continue
        if _is_yoy(h) and "上年同期" not in h.replace("比上年同期", ""):
            yoy_idx = probe
            break
        if _CUMULATIVE_Q3_RE.search(h) and not _is_yoy(h):
            break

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
        return -120.0 <= value <= 120.0
    return True


_CORPUS_NUM_RE = re.compile(r"\(\s*\d[\d,]*(?:\.\d+)?\s*\)|(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?")
_CORPUS_NEG_PREFIX_RE = re.compile(
    r"(?:净亏损|淨虧損|亏损|虧損|亏|虧|净流出|淨流出|流出|减少|減少|下降|下滑|下跌|缩减|縮減|降幅|跌幅)\s*(?:约|約|达|達|为|為)?\s*$"
)


def _extract_corpus_numbers(corpus_text: str) -> List[Tuple[str, float]]:
    if not corpus_text:
        return []
    norm = corpus_text.translate(
        str.maketrans("０１２３４５６７８９，．－％（）", "0123456789,.-%()")
    )
    out: List[Tuple[str, float]] = []
    for m in _CORPUS_NUM_RE.finditer(norm):
        raw = m.group(0).strip()
        val = _parse_numeric(raw)
        if val is not None:
            if val > 0:
                prefix = norm[max(0, m.start() - 10) : m.start()]
                if _CORPUS_NEG_PREFIX_RE.search(prefix):
                    out.append((raw, -val))
                    continue
            out.append((raw, val))
    return out


def verify_metric_in_corpus(
    field: str,
    value: float,
    corpus_text: str,
    *,
    rel_tol: float = 0.015,
) -> Optional[str]:
    """检查抽取出的数值（亿元/元/%）能否在原文核心页中找到对应原始数字表示。

    支持自动还原 元(×1e8)、千元(×1e5)、万元(×1e4)、百万元(×1e2)、亿元(×1) 及括号负数/千分位格式。
    命中则返回匹配到的原始数字字符串，未命中返回 None。
    """
    if not corpus_text:
        return None
    corpus_nums = _extract_corpus_numbers(corpus_text)
    if not corpus_nums:
        return None

    scales = (1.0,) if field in _RATIO_FIELDS else (1.0, 1e2, 1e4, 1e5, 1e8)
    for scale in scales:
        target = value * scale
        tol = max(0.02 * scale if scale == 1.0 else 0.01 * abs(target), abs(target) * rel_tol)
        if scale == 1.0:
            tol = max(0.02, abs(target) * rel_tol)
        for raw, cval in corpus_nums:
            if target > 0 and cval < 0:
                continue
            if target < 0 and cval > 0:
                continue
            if abs(cval - target) <= tol:
                return raw
    return None


def validate_financial_metrics(
    metrics: Dict[str, Optional[float]],
    *,
    report_type: str,
    corpus_text: str = "",
    enforce_corpus_grounding: bool = False,
) -> Tuple[Dict[str, Optional[float]], List[str]]:
    """对抽取出的指标执行确定性跨字段勾稽与原文回溯校验，返回 (清洗后指标, audit_flags)。"""
    cleaned: Dict[str, Optional[float]] = {}
    flags: List[str] = []

    for k in _METRIC_KEYS:
        val = metrics.get(k)
        if val is None:
            cleaned[k] = None
            continue
        fval = float(val)
        if k == "eps" and abs(fval) > 120.0:
            cleaned[k] = None
            flags.append("eps_out_of_range")
            continue
        if k == "revenue_yi" and fval <= 0:
            cleaned[k] = None
            flags.append("revenue_non_positive_dropped")
            continue
        if _passes_gate(k, fval):
            cleaned[k] = round(fval, 4 if k == "eps" else 2)
        else:
            cleaned[k] = None
            flags.append(f"gate_dropped:{k}")

    # 1. EPS 与归母净利润同号硬勾稽
    np_ = cleaned.get("net_profit_yi")
    eps = cleaned.get("eps")
    if np_ is not None and eps is not None and abs(np_) > 0.5 and (np_ * eps < 0):
        cleaned["eps"] = None
        flags.append("eps_sign_mismatch_dropped")

    # 2. EPS 误取同比增减列检测
    eps = cleaned.get("eps")
    if eps is not None and abs(eps) > 5.0:
        for yoy_k in ("net_profit_yoy", "revenue_yoy"):
            yoy_v = cleaned.get(yoy_k)
            if yoy_v is not None and abs(eps - yoy_v) <= 0.05:
                cleaned["eps"] = None
                flags.append("eps_yoy_column_shift_dropped")
                break

    # 3. ROE 与归母净利润同号硬勾稽
    roe = cleaned.get("roe")
    if np_ is not None and roe is not None and abs(np_) > 1.0 and (np_ * roe < 0):
        cleaned["roe"] = None
        flags.append("roe_sign_mismatch_dropped")

    # 4. 营收与归母净利润量级关系门控
    rev = cleaned.get("revenue_yi")
    if rev is not None and np_ is not None and abs(np_) > 10.0 and rev < abs(np_) * 0.15:
        cleaned["revenue_yi"] = None
        flags.append("revenue_vs_profit_anomaly_dropped")

    # 5. 原文数字回溯校验（对 LLM 兜底字段强制开启，杜绝编造整数或幻觉补数）
    if enforce_corpus_grounding and corpus_text:
        for k in _METRIC_KEYS:
            val = cleaned.get(k)
            if val is None:
                continue
            matched = verify_metric_in_corpus(k, val, corpus_text)
            if matched is None:
                cleaned[k] = None
                flags.append(f"llm_ungrounded_dropped:{k}")

    return cleaned, flags


def _sanitize_metrics(raw: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """向后兼容包装：保留原有 _sanitize_metrics 签名。"""
    cleaned, _ = validate_financial_metrics(raw, report_type="UNKNOWN")
    return cleaned


def _is_quarterly_split_table(tbl: ParsedTable) -> bool:
    header_text = " ".join(tbl.headers) + " " + " ".join(
        " ".join(r) for r in tbl.rows[:2]
    )
    return bool(_QUARTERLY_SPLIT_RE.search(header_text))


def _score_core_financial_page(page: ParsedPage) -> int:
    """对页面包含核心财务会计数据表的可能性打分，支持 300+ 页年报动态定位。"""
    text = page.raw_text or ""
    table_text = " ".join(
        (t.table_name or "") + " " + " ".join(t.headers) + " " + " ".join(" ".join(r) for r in t.rows[:6])
        for t in page.tables
    )
    combined = f"{text}\n{table_text}"
    score = 0
    if any(k in combined for k in ("主要会计数据", "主要會計數據", "主要财务指标", "主要財務指標", "主要财务数据")):
        score += 4
    if any(k in combined for k in ("营业收入", "營業收入", "营业总收入", "營業總收入")):
        score += 2
    if any(
        k in combined
        for k in (
            "归属于上市公司股东的净利润",
            "歸屬於上市公司股東的淨利潤",
            "归属于母公司股东的净利润",
            "归属于本行股东的净利润",
        )
    ):
        score += 3
    if any(k in combined for k in ("基本每股收益", "基本每股盈利", "加权平均净资产收益率")):
        score += 2
    if any(k in combined for k in ("总资产", "總資產", "资产总额", "資產總額")):
        score += 1
    if page.tables:
        score += 1
    return score


def select_core_financial_pages(
    pages: List[ParsedPage],
    *,
    max_scan_pages: int = 35,
    top_n: int = 4,
) -> List[ParsedPage]:
    """从前 max_scan_pages 页动态打分精选核心财务数据页（兼容超大年报第 8~35 页）。"""
    window = pages[:max_scan_pages]
    scored = [(p, _score_core_financial_page(p)) for p in window]
    candidates = [item for item in scored if item[1] >= 4]
    if not candidates:
        candidates = [item for item in scored if item[1] >= 2]
    if not candidates:
        return window[:top_n]
    candidates.sort(key=lambda x: (-x[1], x[0].page_num))
    chosen = [p for p, _ in candidates[:top_n]]
    chosen.sort(key=lambda p: p.page_num)
    return chosen


def extract_metrics_with_evidence(
    pages: List[ParsedPage],
    report_type: str,
    period: str = "UNKNOWN",
    *,
    max_scan_pages: int = 35,
) -> Tuple[Dict[str, Optional[float]], Dict[str, int], Dict[str, Dict[str, Any]], List[str]]:
    """规则抽取多期核心财务指标并返回 (metrics, source_pages, raw_evidence, audit_flags)。"""
    found: Dict[str, Optional[float]] = {k: None for k in _METRIC_KEYS}
    source_pages: Dict[str, int] = {}
    raw_evidence: Dict[str, Dict[str, Any]] = {}

    primary_tables: List[Tuple[int, ParsedTable]] = []
    fallback_tables: List[Tuple[int, ParsedTable]] = []

    scan_limit = max_scan_pages if report_type == "A" else min(max_scan_pages, 12)
    for p in pages[:scan_limit]:
        for t in p.tables:
            if _is_quarterly_split_table(t):
                continue
            if "股" in (t.unit or "") and "元" not in (t.unit or ""):
                continue
            is_primary_name = any(
                k in (t.table_name or "")
                for k in ("主要会计数据", "主要會計數據", "主要财务", "主要財務", "会计数据和财务指标")
            )
            has_core_row = any(
                any(kw in " ".join(r) for kw in ("营业收入", "營業收入", "归属于", "歸屬於"))
                for r in t.rows[:10]
            )
            if is_primary_name:
                primary_tables.append((p.page_num, t))
            elif has_core_row and not any(
                k in " ".join(t.headers) for k in ("变动原因", "變動原因")
            ):
                fallback_tables.append((p.page_num, t))

    candidate_tables = primary_tables if primary_tables else fallback_tables

    for page_num, tbl in candidate_tables:
        table_scale, table_unit = _detect_unit_info(tbl.unit)
        header_buf: List[List[str]] = [tbl.headers] if tbl.headers else []
        aligned_headers, compact_headers = _build_aligned_header_labels(header_buf)
        seen_data_row = False

        for row in tbl.rows:
            if not row:
                continue
            if _is_sub_header_row(row):
                if not seen_data_row:
                    header_buf.append(row)
                else:
                    header_buf = [row]
                    seen_data_row = False
                new_aligned, new_compact = _build_aligned_header_labels(header_buf)
                if new_compact:
                    aligned_headers, compact_headers = new_aligned, new_compact
                continue

            seen_data_row = True
            label = re.sub(r"\s+", "", row[0])
            row_scale, row_unit = _detect_unit_info(label, default_scale=table_scale)
            raw_cells = [c.strip() for c in row[1:]]
            compact_cells = [c for c in raw_cells if c]

            # 当表头与数据行均为紧密对齐且无稀疏错位时优先按原始列对齐；
            # 若存在稀疏空列导致原始列取空，自动回退到去空压缩对齐（兼容银行类稀疏合并表）
            aligned_nonempty_ratio = (
                sum(1 for h in aligned_headers if h) / max(1, len(aligned_headers))
                if aligned_headers
                else 0.0
            )
            prefer_aligned = (
                bool(aligned_headers)
                and len(raw_cells) >= len(aligned_headers)
                and aligned_nonempty_ratio >= 0.85
            )
            modes_to_try = (
                ((aligned_headers, raw_cells), (compact_headers, compact_cells))
                if prefer_aligned
                else ((compact_headers, compact_cells), (aligned_headers, raw_cells))
            )

            matched_rules = [
                rule
                for rule in _ROW_RULES
                if any(kw in label for kw in rule[2])
            ]
            # 若同一行标签同时命中多个指标规则（如既含营业收入又含净利润，或同含EPS与ROE），
            # 说明 PDF 解析将多行粘连为单个合并单元格，直接跳过交由 LLM 兜底，避免张冠李戴
            if len(matched_rules) != 1:
                continue

            for field, yoy_field, keywords, is_ratio in matched_rules:
                is_pit = field == "total_assets_yi"
                for active_headers, active_cells in modes_to_try:
                    if not active_headers or not active_cells:
                        continue
                    val_idx, yoy_idx = _choose_target_indices(
                        active_headers, report_type, is_point_in_time=is_pit, period=period
                    )
                    hit_val = False
                    if found[field] is None and val_idx is not None and val_idx < len(active_cells):
                        raw_cell = active_cells[val_idx]
                        num = _parse_numeric(raw_cell)
                        if num is not None:
                            scaled = num if is_ratio else (num * row_scale)
                            if _passes_gate(field, scaled):
                                found[field] = scaled
                                source_pages[field] = page_num
                                raw_evidence[field] = {
                                    "raw": raw_cell,
                                    "unit": ("%" if field == "roe" else "元/股") if is_ratio else row_unit,
                                    "page": page_num,
                                    "source": "rule",
                                }
                                hit_val = True
                    if (
                        yoy_field
                        and found[yoy_field] is None
                        and yoy_idx is not None
                        and yoy_idx < len(active_cells)
                    ):
                        raw_yoy = active_cells[yoy_idx]
                        yoy = _parse_numeric(raw_yoy)
                        if yoy is not None and _passes_gate(yoy_field, yoy):
                            found[yoy_field] = yoy
                            source_pages[yoy_field] = page_num
                            raw_evidence[yoy_field] = {
                                "raw": raw_yoy,
                                "unit": "%",
                                "page": page_num,
                                "source": "rule",
                            }
                    if hit_val or found[field] is not None:
                        break

    cleaned, flags = validate_financial_metrics(
        found, report_type=report_type, enforce_corpus_grounding=False
    )
    for k in _METRIC_KEYS:
        if cleaned.get(k) is None:
            source_pages.pop(k, None)
            raw_evidence.pop(k, None)

    return cleaned, source_pages, raw_evidence, flags


def extract_metrics_by_rules(
    pages: List[ParsedPage],
    report_type: str,
    period: str = "UNKNOWN",
) -> Dict[str, Optional[float]]:
    """向后兼容入口：返回规则抽取并过勾稽后的核心财务指标字典。"""
    metrics, _, _, _ = extract_metrics_with_evidence(pages, report_type, period=period)
    return metrics


async def extract_and_save_financial_metrics(
    *,
    doc_id: str,
    pages: List[ParsedPage],
    metadata: Dict[str, Any],
    sqlite_store: SQLiteStore,
    llm_client: Optional[LLMClient] = None,
    skip_structured: bool = False,
) -> Dict[str, Any]:
    """执行规则优先 + 跨字段勾稽 + LLM 原文回溯兜底抽取并落库 financial_metrics。"""
    ensure_finance_schema(sqlite_store)
    stock_code = str(metadata.get("stock_code") or "").strip()
    period = str(metadata.get("period") or "UNKNOWN").strip()
    company_name = str(metadata.get("company_name") or stock_code).strip()
    report_type = str(metadata.get("report_type") or "UNKNOWN").strip()

    if not stock_code or period == "UNKNOWN":
        return {"status": "skipped", "reason": "missing_stock_code_or_period"}

    rule_metrics, source_pages, raw_evidence, audit_flags = extract_metrics_with_evidence(
        pages, report_type, period=period, max_scan_pages=35
    )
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
        target_pages = select_core_financial_pages(pages, max_scan_pages=35, top_n=4)
        snippets: List[str] = []
        page_text_map: Dict[int, str] = {}
        for p in target_pages:
            p_parts: List[str] = [f"=== 第{p.page_num}页 ==="]
            for t in p.tables:
                p_parts.extend(t.to_markdown_chunks(max_chars=1800))
            if p.raw_text:
                p_parts.append(p.raw_text[:2500])
            p_str = "\n".join(p_parts)
            page_text_map[p.page_num] = p_str
            snippets.append(p_str)
        context = "\n".join(snippets)[:12000]

        prompt = (
            f"请从下面「{company_name}({stock_code}) {period}」财报核心会计数据页原文与表格中，"
            f"抽取核心财务指标。\n"
            f"规则：\n"
            f"1. 所有金额统一换算成【亿元】（注意检查表头单位是元、千元、万元还是百万元！）。\n"
            f"2. 三季报必须取「年初至报告期末 / 1-9月 / 1至9月」累计值，严禁取单季 7-9 月值；年报取本报告期/年末值。\n"
            f"3. 括号里的数字（如 (2,006.90)）表示负数；严禁把同比增减幅度(%)错当成 EPS 或金额。\n"
            f"4. 原文未披露绝对额（或仅含模糊约数）的字段必须填 null，严禁估算或填 0。\n"
            f"5. 重点补全缺失字段：{', '.join(missing)}。\n\n"
            f"【财报资料】\n{context}"
        )
        try:
            llm_parsed, _ = await llm_client.structured_output(
                [{"role": "user", "content": prompt}],
                StructuredFinancialMetrics,
                temperature=0.0,
            )
            llm_cleaned, llm_flags = validate_financial_metrics(
                llm_parsed.model_dump(),
                report_type=report_type,
                corpus_text=context,
                enforce_corpus_grounding=True,
            )
            audit_flags.extend(llm_flags)
            had_rule_before = any(rule_metrics.get(k) is not None for k in _METRIC_KEYS)
            filled_by_llm = 0
            for k in _METRIC_KEYS:
                if rule_metrics.get(k) is None and llm_cleaned.get(k) is not None:
                    val = llm_cleaned[k]
                    assert val is not None
                    rule_metrics[k] = val
                    filled_by_llm += 1
                    for pnum, ptxt in page_text_map.items():
                        raw_hit = verify_metric_in_corpus(k, val, ptxt)
                        if raw_hit is not None:
                            source_pages[k] = pnum
                            raw_evidence[k] = {
                                "raw": raw_hit,
                                "unit": "normalized",
                                "page": pnum,
                                "source": "llm",
                            }
                            break
            if filled_by_llm > 0:
                source_tag = "rule+llm" if had_rule_before else "llm"
        except Exception:
            audit_flags.append("llm_fallback_error")

    # 合并后的最终跨字段勾稽复核
    rule_metrics, final_flags = validate_financial_metrics(
        rule_metrics, report_type=report_type, enforce_corpus_grounding=False
    )
    for flg in final_flags:
        if flg not in audit_flags:
            audit_flags.append(flg)
    for k in _METRIC_KEYS:
        if rule_metrics.get(k) is None:
            source_pages.pop(k, None)
            raw_evidence.pop(k, None)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite_store.lock:
        sqlite_store.conn.execute(
            """
            INSERT INTO financial_metrics (
                stock_code, period, company_name, report_type,
                revenue_yi, revenue_yoy, net_profit_yi, net_profit_yoy,
                deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps,
                extraction_source, source_doc_id,
                source_pages_json, raw_evidence_json, audit_flags_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                source_pages_json = excluded.source_pages_json,
                raw_evidence_json = excluded.raw_evidence_json,
                audit_flags_json = excluded.audit_flags_json,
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
                json.dumps(source_pages, ensure_ascii=False),
                json.dumps(raw_evidence, ensure_ascii=False),
                json.dumps(audit_flags, ensure_ascii=False),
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
        "source_pages": source_pages,
        "audit_flags": audit_flags,
    }
