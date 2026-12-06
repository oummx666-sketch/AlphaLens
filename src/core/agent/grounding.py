# -*- coding: utf-8 -*-
"""领域无关的答案级数字核验器（Answer Grounding Check）。

在 Agent 生成最终回答后，基于确定性规则核验正文中的业务数值是否都能在
本轮工具输出证据中找到同号、同量纲来源依据，量化无依据数字率（Unsupported Number Rate）。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

# 识别业务计量单位后缀（长单位优先，避免「万亿元」被拆成「万」+「亿元」）
_UNIT_PATTERN = (
    r"(?:%|％|万亿元|萬億元|亿元|億元|百万元|百萬元|万元|萬元|千元|元/股|元|"
    r"个百分点|百分点|個百分點|百分點|倍|ms|MB|GB|KB|s|秒|小时|小時|股|家|份|项|条)"
)

# 强业务数值正则：带小数点 / 千分位 / 百分号 / 明确单位后缀
_SALIENT_NUM_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(-?\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|-?\d+\.\d+|-?\d+)(?:\s*({_UNIT_PATTERN}))?(?![A-Za-z0-9_])"
)

# 明确表达负向语义的前缀词（仅允许「亏损 239.44亿元」类中文口语去负号写法匹配负证据，绝不放行「盈利 239.44亿元」）
_NEGATIVE_CONTEXT_RE = re.compile(
    r"(?:净亏损|淨虧損|亏损|虧損|亏|虧|净流出|淨流出|流出|减少|減少|下降|下滑|下跌|缩减|縮減|降幅|跌幅|负增长|負增長|为负|為負)\s*(?:约|約|达|達|为|為|近|超|超过|超過)?\s*$"
)

# 需要先屏蔽的非业务噪声模式（日期、报告期、页码、步骤、编号、有序列表等）
_NOISE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # ISO / 斜杠日期
    re.compile(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b"),
    # 报告期与年份（如 2025年、2026Q3、2025A、2026H1）
    re.compile(r"\b(?:19|20)\d{2}(?:[AQH][1-4]?|年(?:度)?)\b", re.IGNORECASE),
    re.compile(r"(?:19|20)\d{2}\s*年"),
    # 月份与日期区间（如 1-9月、7至9月、9月30日、12月31日）
    re.compile(r"\d{1,2}\s*[-－~～至]\s*\d{1,2}\s*月"),
    re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*日"),
    re.compile(r"\d{1,2}\s*月"),
    # 页码、步骤、Top-K、排名引用
    re.compile(r"第\s*\d+\s*[页頁条條步章节章節项項名位]"),
    re.compile(r"\b(?:p|pp|page|step|top|rank|hit|mrr)\.?\s*[-@#:]?\s*\d+\b", re.IGNORECASE),
    # 通用代码/ID 标识符（如 doc_123456、tr_9988、6 位纯编码）
    re.compile(r"\b[A-Za-z]{1,6}[-_]\w*\d+\w*\b"),
    re.compile(r"(?<!\d)\d{6}(?!\d)"),
    # 行首 Markdown 标题与有序列表序号（如 `1. `、`2、`、`(1)`、`（2）`）
    re.compile(r"(?m)^\s*(?:#{1,6}\s*)?(?:\d+[.、\)]|[\(（]\d+[\)）])"),
    # 行内括号编号（如 `(1)`、`（2）`）
    re.compile(r"[\(（]\d{1,2}[\)）]"),
    # 常见计数词（如 3家、2份、5条、10项）
    re.compile(r"(?<![.\d])\d{1,2}\s*(?:家|份|条|项|个|种|类|轮|次|步)"),
)

_EVIDENCE_NUM_RE = re.compile(
    r"\(\s*\d[\d,]*(?:\.\d+)?\s*\)|(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?"
)

_COUNT_ONLY_UNITS = frozenset({"家", "份", "项", "条"})

# 按单位长度降序匹配，支持 万亿元 <-> 亿元 <-> 百万元 <-> 万元 <-> 千元 <-> 元 双向换算
_UNIT_CONVERSION_FACTORS: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
    ("万亿元", (1.0, 1e4, 1e6, 1e8, 1e9, 1e12)),
    ("萬億元", (1.0, 1e4, 1e6, 1e8, 1e9, 1e12)),
    ("百万元", (1.0, 1e-6, 1e-2, 1e2, 1e6)),
    ("百萬元", (1.0, 1e-6, 1e-2, 1e2, 1e6)),
    ("亿元", (1.0, 1e-4, 1e2, 1e4, 1e5, 1e8)),
    ("億元", (1.0, 1e-4, 1e2, 1e4, 1e5, 1e8)),
    ("万元", (1.0, 1e-8, 1e-4, 1e-2, 1e4)),
    ("萬元", (1.0, 1e-8, 1e-4, 1e-2, 1e4)),
    ("千元", (1.0, 1e-9, 1e-5, 1e-1, 1e3)),
    ("元", (1.0, 1e-12, 1e-8, 1e-4, 1e-2)),
    ("%", (1.0, 0.01)),
    ("％", (1.0, 0.01)),
)


@dataclass
class GroundingReport:
    total_numbers: int = 0
    grounded_numbers: int = 0
    unsupported_numbers: List[str] = field(default_factory=list)
    unsupported_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_text(text: str) -> str:
    return (text or "").translate(
        str.maketrans("０１２３４５６７８９，．－％（）", "0123456789,.-%()")
    )


def _mask_noise(text: str) -> str:
    masked = _normalize_text(text)
    for pat in _NOISE_PATTERNS:
        masked = pat.sub(" ", masked)
    return masked


def _extract_salient_numbers_with_context(text: str) -> List[Tuple[str, float, bool]]:
    """提取业务数值及其是否处于明确负向语义前缀上下文（如「亏损 239.44亿元」）。"""
    masked = _mask_noise(text)
    results: List[Tuple[str, float, bool]] = []
    for m in _SALIENT_NUM_RE.finditer(masked):
        num_str = m.group(1)
        unit = (m.group(2) or "").strip()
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
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue

        prefix = masked[max(0, m.start() - 12) : m.start()]
        allow_neg_ctx = bool(val > 0 and _NEGATIVE_CONTEXT_RE.search(prefix))
        raw_display = f"{num_str}{unit}" if unit else num_str
        results.append((raw_display, val, allow_neg_ctx))
    return results


def extract_salient_numbers(text: str) -> List[Tuple[str, float]]:
    """从文本中提取有业务意义的数值，返回 [(原始展示串, 浮点值), ...]。"""
    return [(raw, val) for raw, val, _ in _extract_salient_numbers_with_context(text)]


def _extract_evidence_numbers(evidence_texts: Sequence[str]) -> List[float]:
    nums: List[float] = []
    for txt in evidence_texts:
        if not txt:
            continue
        norm = _normalize_text(txt)
        for m in _EVIDENCE_NUM_RE.finditer(norm):
            raw = m.group(0).strip()
            neg = False
            if raw.startswith("(") and raw.endswith(")"):
                neg = True
                raw = raw[1:-1].strip()
            try:
                val = float(raw.replace(",", ""))
                nums.append(-abs(val) if neg else val)
            except ValueError:
                continue
    return nums


def _matches_same_sign(ev: float, target: float, tol: float) -> bool:
    if target > 0 and ev < 0:
        return False
    if target < 0 and ev > 0:
        return False
    return abs(ev - target) <= tol


def _is_number_grounded(
    raw_display: str,
    val: float,
    evidence_nums: Sequence[float],
    rel_tol: float,
    abs_tol: float,
    *,
    allow_neg_context: bool = False,
) -> bool:
    factors: Tuple[float, ...] = (1.0,)
    for u_key, u_factors in _UNIT_CONVERSION_FACTORS:
        if raw_display.endswith(u_key):
            factors = u_factors
            break

    candidate_vals = [val]
    if allow_neg_context and val > 0:
        candidate_vals.append(-val)

    for cval in candidate_vals:
        for factor in factors:
            target = cval * factor
            tol = max(abs_tol * (factor if factor >= 1.0 else 1.0), abs(target) * rel_tol)
            for ev in evidence_nums:
                if _matches_same_sign(ev, target, tol):
                    return True
    return False


def verify_answer_grounding(
    answer: str,
    evidence_texts: Sequence[str],
    *,
    rel_tol: float = 0.015,
    abs_tol: float = 0.02,
) -> GroundingReport:
    """核验回答中的每个业务数值是否能在 evidence_texts 中找到严格同号的匹配依据。"""
    salient = _extract_salient_numbers_with_context(answer)
    if not salient:
        return GroundingReport(
            total_numbers=0,
            grounded_numbers=0,
            unsupported_numbers=[],
            unsupported_rate=0.0,
        )

    evidence_nums = _extract_evidence_numbers(evidence_texts)
    grounded = 0
    unsupported: List[str] = []

    for raw_display, val, allow_neg_ctx in salient:
        if _is_number_grounded(
            raw_display,
            val,
            evidence_nums,
            rel_tol,
            abs_tol,
            allow_neg_context=allow_neg_ctx,
        ):
            grounded += 1
        else:
            unsupported.append(raw_display)

    total = len(salient)
    rate = round(len(unsupported) / total, 4) if total > 0 else 0.0
    return GroundingReport(
        total_numbers=total,
        grounded_numbers=grounded,
        unsupported_numbers=unsupported,
        unsupported_rate=rate,
    )
