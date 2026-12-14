# -*- coding: utf-8 -*-
"""领域无关的答案级数字核验器：真实证据、同号、同量纲与等值换算。"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

_UNIT_PATTERN = (
    r"(?:%|％|万亿元|萬億元|亿元|億元|百万元|百萬元|万元|萬元|千元|元/股|元|"
    r"个百分点|百分点|個百分點|百分點|倍|ms|MB|GB|KB|s|秒|小时|小時|股|家|份|项|条)"
)
_SALIENT_NUM_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(-?\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|-?\d+\.\d+|-?\d+)(?:\s*({_UNIT_PATTERN}))?(?![A-Za-z0-9_])"
)
_NEGATIVE_CONTEXT_RE = re.compile(
    r"(?:净亏损|淨虧損|亏损|虧損|亏|虧|净流出|淨流出|流出|减少|減少|下降|下滑|下跌|缩减|縮減|降幅|跌幅|负增长|負增長|为负|為負)\s*(?:约|約|达|達|为|為|近|超|超过|超過)?\s*$"
)
_NOISE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b(?:19|20)\d{2}(?:[AQH][1-4]?|年(?:度)?)\b", re.IGNORECASE),
    re.compile(r"(?:19|20)\d{2}\s*年"),
    re.compile(r"\d{1,2}\s*[-－~～至]\d{1,2}\s*月"),
    re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*日"),
    re.compile(r"\d{1,2}\s*月"),
    re.compile(r"第\s*\d+\s*[页頁条條步章节章節项項名位]"),
    re.compile(r"\b(?:p|pp|page|step|top|rank|hit|mrr)\.?\s*[-@#:]?\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b[A-Za-z]{1,6}[-_]\w*\d+\w*\b"),
    # 六位编码不吞紧跟计量单位或带小数点的完整金额（如 123456.78亿元）。
    re.compile(rf"(?<![.\d])\d{{6}}(?![.\d])(?!\s*{_UNIT_PATTERN})"),
    # 点号序号必须有后续空白，避免把行首 12.34亿元 截成 34亿元。
    re.compile(r"(?m)^\s*(?:#{1,6}\s*)?(?:\d+(?:\.\s+|[、\)])|[\(（]\d+[\)）])"),
    re.compile(r"[\(（]\d{1,2}[\)）]"),
    re.compile(r"(?<![.\d])\d{1,2}\s*(?:家|份|条|项|个|种|类|轮|次|步)"),
)
_EVIDENCE_NUM_RE = re.compile(
    r"\(\s*\d[\d,]*(?:\.\d+)?\s*\)|(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?"
)
_EVIDENCE_UNIT_RE = re.compile(rf"\s*({_UNIT_PATTERN})")
_COUNT_ONLY_UNITS = frozenset({"家", "份", "项", "条"})
_MONEY_UNITS = frozenset({"万亿元", "萬億元", "亿元", "億元", "百万元", "百萬元", "万元", "萬元", "千元", "元"})
_PERCENT_UNITS = frozenset({"%", "％", "个百分点", "百分点", "個百分點", "百分點"})
_ALL_UNITS = tuple(sorted(_MONEY_UNITS | _PERCENT_UNITS | {
    "元/股", "倍", "ms", "MB", "GB", "KB", "s", "秒", "小时", "小時", "股", "家", "份", "项", "条"
}, key=len, reverse=True))
_MONEY_TO_YUAN: Dict[str, float] = {
    "万亿元": 1e12,
    "萬億元": 1e12,
    "亿元": 1e8,
    "億元": 1e8,
    "百万元": 1e6,
    "百萬元": 1e6,
    "万元": 1e4,
    "萬元": 1e4,
    "千元": 1e3,
    "元": 1.0,
}
_UNIT_CONVERSION_FACTORS: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
    ("万亿元", (1.0, 1e4, 1e6, 1e8, 1e9, 1e12)),
    ("萬億元", (1.0, 1e4, 1e6, 1e8, 1e9, 1e12)),
    ("百万元", (1.0, 1e2, 1e6)),
    ("百萬元", (1.0, 1e2, 1e6)),
    ("亿元", (1.0, 1e2, 1e4, 1e5, 1e8)),
    ("億元", (1.0, 1e2, 1e4, 1e5, 1e8)),
    ("万元", (1.0, 1e-4, 1e-2, 1e4)),
    ("萬元", (1.0, 1e-4, 1e-2, 1e4)),
    ("千元", (1.0, 1e-5, 1e-1, 1e3)),
    ("元", (1.0,)),
)
_EVIDENCE_META_KEYS = frozenset({
    "ok", "query", "sql", "count", "total", "row_count", "error", "columns",
    "mode", "domain", "degraded", "filters", "limit", "top_k", "message",
    "warning", "truncated", "auto_filters_applied", "filter_fallback",
    "dropped_filters", "fallback_note", "rerank_degraded", "latency_ms",
    "prompt_tokens", "completion_tokens", "total_tokens", "status",
    "rank", "page", "page_num", "pages", "total_pages", "page_range",
    "score", "doc_id", "chunk_id", "chunk_type", "source", "expression",
    "memory_id", "category", "created_at", "updated_at", "preview",
})
_PURE_NUM_STR_RE = re.compile(r"^\s*-?\d[\d,]*(?:\.\d+)?\s*$")
_ROW_TECH_KEYS = frozenset({
    "id", "doc_id", "chunk_id", "source_path", "created_at", "updated_at",
})


@dataclass
class GroundingReport:
    total_numbers: int = 0
    grounded_numbers: int = 0
    unsupported_numbers: List[str] = field(default_factory=list)
    unsupported_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _append_scalar(output: List[str], value: Any, unit_suffix: str = "") -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        text = str(value)
        output.append(f"{text}{unit_suffix}" if unit_suffix else text)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped:
            output.append(stripped)


def extract_evidence_texts_from_tool_result(res: Dict[str, Any]) -> List[str]:
    """按工具结构精准抽取真实业务证据，剥离排名/页码/得分/行数/公式与错误元信息。"""
    if not isinstance(res, dict) or res.get("ok") is not True:
        return []
    output: List[str] = []
    consumed_keys = {"snippets", "pages", "rows", "memories", "documents"}

    # 1. 检索片段 / 精读页：仅提取正文 text/content，绝不将 rank/page/score 混入证据池
    for key in ("snippets", "pages"):
        items = res.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    for text_key in ("text", "content"):
                        _append_scalar(output, item.get(text_key))
                else:
                    _append_scalar(output, item)

    # 2. 结构化 SQL 行结果：保留所有业务列（含 total/count/score 等），若行含 unit 列则与数值绑定
    rows = res.get("rows")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                raw_unit = row.get("unit")
                row_unit = (
                    raw_unit.strip()
                    if isinstance(raw_unit, str) and raw_unit.strip() in _ALL_UNITS
                    else ""
                )
                for col, val in row.items():
                    col_name = str(col)
                    if col_name.startswith("_") or col_name.lower() in _ROW_TECH_KEYS:
                        continue
                    if col_name.lower() == "unit":
                        continue
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        _append_scalar(output, val, row_unit)
                    elif isinstance(val, str):
                        stripped = val.strip()
                        if row_unit and stripped and _PURE_NUM_STR_RE.match(_normalize_text(stripped)):
                            output.append(f"{stripped}{row_unit}")
                        else:
                            _append_scalar(output, stripped)
                    else:
                        _append_scalar(output, val)
            else:
                _append_scalar(output, row)

    # 3. 跨会话长期记忆：仅提取正文 content
    memories = res.get("memories")
    if isinstance(memories, list):
        for mem in memories:
            if isinstance(mem, dict):
                _append_scalar(output, mem.get("content"))
            else:
                _append_scalar(output, mem)

    # 4. 文档清单：仅提取标签与非技术性业务元信息文本（排除 pages 页数与 total）
    documents = res.get("documents")
    if isinstance(documents, list):
        for doc in documents:
            if isinstance(doc, dict):
                _append_scalar(output, doc.get("doc_label") or doc.get("file_name"))
                meta = doc.get("meta")
                if isinstance(meta, dict):
                    for mk, mv in meta.items():
                        if not str(mk).startswith("_") and str(mk).lower() not in _EVIDENCE_META_KEYS:
                            _append_scalar(output, mv)

    # 5. 其余非元信息字段（如计算器 result/raw_result、裁剪 summary、嵌套业务正文等；
    #    expression/row_count/rank/page/score/query/sql 等已由 _EVIDENCE_META_KEYS 屏蔽）
    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                name = str(key)
                if name.startswith("_") or name.lower() in _EVIDENCE_META_KEYS:
                    continue
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            _append_scalar(output, value)

    for key, item in res.items():
        name = str(key)
        if name in consumed_keys or name.startswith("_") or name.lower() in _EVIDENCE_META_KEYS:
            continue
        visit(item)
    return output


def _normalize_text(text: str) -> str:
    return (text or "").translate(
        str.maketrans("０１２３４５６７８９，．－％（）", "0123456789,.-%()")
    )


def _mask_noise(text: str) -> str:
    masked = _normalize_text(text)
    for pattern in _NOISE_PATTERNS:
        masked = pattern.sub(" ", masked)
    return masked


def _extract_salient_numbers_with_context(text: str) -> List[Tuple[str, float, bool]]:
    masked = _mask_noise(text)
    results: List[Tuple[str, float, bool]] = []
    for match in _SALIENT_NUM_RE.finditer(masked):
        num_str = match.group(1)
        unit = (match.group(2) or "").strip()
        if unit in _COUNT_ONLY_UNITS:
            continue
        has_decimal = "." in num_str
        has_comma = "," in num_str
        has_unit = bool(unit)
        digits_only = num_str.lstrip("-").replace(",", "")
        if not has_decimal and not has_comma and not has_unit:
            continue
        if not has_decimal and not has_unit and len(digits_only) >= 6 and not has_comma:
            continue
        try:
            value = float(num_str.replace(",", ""))
        except ValueError:
            continue
        prefix = masked[max(0, match.start() - 12) : match.start()]
        negative_context = bool(value > 0 and _NEGATIVE_CONTEXT_RE.search(prefix))
        raw_display = f"{num_str}{unit}" if unit else num_str
        results.append((raw_display, value, negative_context))
    return results


def extract_salient_numbers(text: str) -> List[Tuple[str, float]]:
    """从文本中提取有业务意义的数值，返回 [(原始展示串, 浮点值), ...]。"""
    return [(raw, value) for raw, value, _ in _extract_salient_numbers_with_context(text)]


def _extract_evidence_numbers(evidence_texts: Sequence[str]) -> List[Tuple[float, str]]:
    numbers: List[Tuple[float, str]] = []
    for text in evidence_texts:
        if not text:
            continue
        normalized = _normalize_text(str(text))
        for match in _EVIDENCE_NUM_RE.finditer(normalized):
            raw = match.group(0).strip()
            parenthesized = raw.startswith("(") and raw.endswith(")")
            if parenthesized:
                raw = raw[1:-1].strip()
            try:
                value = float(raw.replace(",", ""))
            except ValueError:
                continue
            prefix = normalized[max(0, match.start() - 12) : match.start()]
            if parenthesized or (value > 0 and _NEGATIVE_CONTEXT_RE.search(prefix)):
                value = -abs(value)
            unit_match = _EVIDENCE_UNIT_RE.match(normalized, match.end())
            unit = unit_match.group(1) if unit_match else ""
            numbers.append((value, unit))
    return numbers


def _unit_from_display(raw_display: str) -> str:
    return next((unit for unit in _ALL_UNITS if raw_display.endswith(unit)), "")


def _unit_category(unit: str) -> str:
    if unit in _MONEY_UNITS:
        return "money"
    if unit in _PERCENT_UNITS:
        return "percent"
    if unit == "元/股":
        return "money_per_share"
    return "other" if unit else "none"


def _conversion_factors(raw_display: str) -> Tuple[float, ...]:
    for unit, factors in _UNIT_CONVERSION_FACTORS:
        if raw_display.endswith(unit):
            return factors
    return (1.0,)


def _matches_same_sign(evidence: float, target: float, tolerance: float) -> bool:
    # 零值不与任何非零值因换算或容差而互相匹配。
    if evidence == 0.0 or target == 0.0:
        return evidence == 0.0 and target == 0.0
    if target > 0 and evidence < 0:
        return False
    if target < 0 and evidence > 0:
        return False
    return abs(evidence - target) <= tolerance


def _is_number_grounded(
    raw_display: str,
    value: float,
    evidence_numbers: Sequence[Tuple[float, str]],
    rel_tol: float,
    abs_tol: float,
    *,
    allow_neg_context: bool = False,
) -> bool:
    answer_unit = _unit_from_display(raw_display)
    answer_category = _unit_category(answer_unit)
    # “亏损 100”只对应负证据，不再同时拿 +100 去匹配正利润。
    candidates = [-value] if allow_neg_context and value > 0 else [value]
    for candidate in candidates:
        for evidence, evidence_unit in evidence_numbers:
            evidence_category = _unit_category(evidence_unit)
            if (
                answer_category != "none"
                and evidence_category != "none"
                and answer_category != evidence_category
            ):
                continue
            if answer_category == "money" and evidence_category == "money":
                # 双方均带明确货币单位：统一换算到“元”严格对比，彻底杜绝 1元 支撑 1亿元
                ans_scale = _MONEY_TO_YUAN[answer_unit]
                ev_scale = _MONEY_TO_YUAN[evidence_unit]
                target_yuan = candidate * ans_scale
                evidence_yuan = evidence * ev_scale
                tol_yuan = max(abs_tol * ans_scale, abs(target_yuan) * rel_tol)
                if _matches_same_sign(evidence_yuan, target_yuan, tol_yuan):
                    return True
                continue
            if answer_category == "money":
                factors = _conversion_factors(raw_display)
            elif answer_category == "percent":
                # 百分号证据只做同单位比较；无单位行数据可表示 7.5 或 0.075。
                factors = (1.0,) if evidence_category == "percent" else (1.0, 0.01)
            elif answer_category == "none" and evidence_category == "percent":
                factors = (100.0,)
            else:
                factors = (1.0,)
            for factor in factors:
                target = candidate * factor
                # 无单位证据缩小换算时禁止将极小小数误当亿级金额（如 0.0123 匹配 123.45亿元）
                if answer_category == "money" and factor < 1.0 and abs(target) < 1.0:
                    continue
                tolerance = max(abs_tol * factor, abs(target) * rel_tol)
                if _matches_same_sign(evidence, target, tolerance):
                    return True
    return False


def verify_answer_grounding(
    answer: str,
    evidence_texts: Sequence[str],
    *,
    rel_tol: float = 0.015,
    abs_tol: float = 0.02,
) -> GroundingReport:
    """核验回答中的业务数值是否有同号、同量纲的真实来源依据。"""
    salient = _extract_salient_numbers_with_context(answer)
    if not salient:
        return GroundingReport()
    evidence_numbers = _extract_evidence_numbers(evidence_texts)
    grounded = 0
    unsupported: List[str] = []
    for raw_display, value, negative_context in salient:
        if _is_number_grounded(
            raw_display,
            value,
            evidence_numbers,
            rel_tol,
            abs_tol,
            allow_neg_context=negative_context,
        ):
            grounded += 1
        else:
            unsupported.append(raw_display)
    total = len(salient)
    return GroundingReport(
        total_numbers=total,
        grounded_numbers=grounded,
        unsupported_numbers=unsupported,
        unsupported_rate=round(len(unsupported) / total, 4) if total else 0.0,
    )
