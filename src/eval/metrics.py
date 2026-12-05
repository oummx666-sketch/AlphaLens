# -*- coding: utf-8 -*-
"""客观评测指标计算与错误归因模块（无泄露、代码硬算）。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.core.retrieval import RetrievedChunk

_REFUSAL_MARKERS = (
    "未披露",
    "没有相关信息",
    "未提及",
    "未在",
    "无法确定",
    "未找到",
    "暂无",
    "未提供",
    "资料中未",
    "报告中未",
    "不包含",
    "没有披露",
    "未公布",
)


@dataclass
class RetrievalCaseResult:
    case_id: str
    query: str
    category: str
    mode: str
    hit_at_k: float
    mrr_at_k: float
    matched_rank: Optional[int]
    latency_ms: float


@dataclass
class AgentCaseResult:
    case_id: str
    category: str
    split: str
    question: str
    passed: bool
    error_type: str  # none | wrong_number | missing_entity | refusal_fail | tool_mismatch | runtime_error
    reason: str
    tools_used: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    total_tokens: int = 0
    answer_preview: str = ""


def extract_numbers(text: str) -> List[float]:
    """从回答文本中抽取全部浮点数（兼容千分位逗号和正负号）。"""
    cleaned = (text or "").replace(",", "").replace("−", "-")
    raw = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?", cleaned)
    nums: List[float] = []
    for item in raw:
        try:
            nums.append(float(item))
        except ValueError:
            continue
    return nums


def number_matches_any(
    expected: float, candidates: Sequence[float], rel_tol: float = 0.015, abs_tol: float = 0.08
) -> bool:
    for c in candidates:
        if abs(c - expected) <= max(abs_tol, abs(expected) * rel_tol):
            return True
    return False


def evaluate_retrieval_hits(
    hits: Sequence[RetrievedChunk],
    *,
    expected_stock_code: Optional[str] = None,
    expected_period: Optional[str] = None,
    expected_keywords: Sequence[str] = (),
    expected_pages: Sequence[int] = (),
) -> Tuple[float, float, Optional[int]]:
    """计算单条检索题的 (Hit@K, MRR@K, matched_rank)。

    命中要求：
    1. 若指定 expected_stock_code / expected_period，元数据必须精确一致（防串公司、防串期）；
    2. 若指定 expected_pages，命中页码在其集合内；
    3. 若指定 expected_keywords，片段文本必须命中全部关键词（或至少命中 >=1 组关键词）。
    """
    page_set = set(expected_pages)
    for rank, h in enumerate(hits, 1):
        meta = h.metadata or {}
        if expected_stock_code and meta.get("stock_code") != expected_stock_code:
            continue
        if expected_period and meta.get("period") != expected_period:
            continue
        if page_set and h.page_num not in page_set:
            continue
        if expected_keywords:
            text_norm = re.sub(r"\s+", "", h.text or "")
            if not all(kw in text_norm for kw in expected_keywords):
                continue
        return 1.0, 1.0 / rank, rank
    return 0.0, 0.0, None


def evaluate_agent_answer(
    *,
    answer: str,
    tools_used: Sequence[str],
    qtype: str,
    expected_entities: Sequence[str] = (),
    expected_numbers: Sequence[float] = (),
    required_tools_any: Sequence[str] = (),
    forbidden_substrings: Sequence[str] = (),
) -> Tuple[bool, str, str]:
    """规则客观判分（不依赖同源模型自判自，返回 (passed, error_type, reason)）。"""
    ans = (answer or "").strip()
    if not ans:
        return False, "runtime_error", "回答为空"

    if qtype in ("no_answer", "boundary"):
        has_refusal = any(m in ans for m in _REFUSAL_MARKERS)
        hit_forbidden = [f for f in forbidden_substrings if f in ans]
        if hit_forbidden:
            return False, "refusal_fail", f"命中禁止编造/误引词: {hit_forbidden}"
        if not has_refusal:
            return False, "refusal_fail", "未明确拒答或说明资料未披露"
        return True, "none", "正确识别无答案/语义边界并拒答"

    # 事实 / 聚合 / 计算 / 复合 / 多轮题
    missing_entities = [e for e in expected_entities if e not in ans]
    if missing_entities:
        return False, "missing_entity", f"回答缺失关键实体/结论词: {missing_entities}"

    if expected_numbers:
        found_nums = extract_numbers(ans)
        missing_nums = [
            num for num in expected_numbers if not number_matches_any(num, found_nums)
        ]
        if missing_nums:
            return (
                False,
                "wrong_number",
                f"关键数值未命中（容差 1.5%）: expected={missing_nums}",
            )

    if required_tools_any:
        if not any(t in tools_used for t in required_tools_any):
            return (
                False,
                "tool_mismatch",
                f"未调用预期工具（期望其一 {list(required_tools_any)}，实际 {list(tools_used)}）",
            )

    return True, "none", "实体、数值与工具路径校验通过"
