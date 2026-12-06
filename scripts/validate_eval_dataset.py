# -*- coding: utf-8 -*-
"""评测题库防泄题与质量门禁自动化审计脚本。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

_GENERIC_KEYWORDS = frozenset(
    {"风险", "酒", "汽车", "光伏", "营业收入", "净利润", "现金流", "总资产", "收入", "利润"}
)

_LEAKY_LONG_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?|\d{6,}\.\d+")


def validate_retrieval_cases(cases: Sequence[Dict[str, Any]]) -> List[str]:
    """审计检索消融题库：拦截缺少页码标注、泛化单字判分与 Query 泄露答案。"""
    issues: List[str] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(cases, 1):
        cid = str(item.get("id") or f"#{idx}")
        if cid in seen_ids:
            issues.append(f"[retrieval:{cid}] 重复题目 ID")
        seen_ids.add(cid)

        query = str(item.get("query") or "").strip()
        if not query:
            issues.append(f"[retrieval:{cid}] query 为空")
            continue

        # 1. 禁止 query 中出现财报原文精确长数字（如 168,838,102,514.79）
        if _LEAKY_LONG_NUMBER_RE.search(query):
            issues.append(f"[retrieval:{cid}] query 疑似泄露原文精确答案数字: {query}")

        # 2. 必须标注 expected_pages（非空正整数列表）
        pages = item.get("expected_pages")
        if not isinstance(pages, list) or not pages or not all(isinstance(p, int) and p > 0 for p in pages):
            issues.append(f"[retrieval:{cid}] 缺少合法 expected_pages 页级精标")

        # 3. 禁止仅用泛化词或把长答案词直接写进 query
        kws = [str(k).strip() for k in (item.get("expected_keywords") or []) if str(k).strip()]
        if kws and all(k in _GENERIC_KEYWORDS or len(k) <= 1 for k in kws):
            issues.append(f"[retrieval:{cid}] expected_keywords 过于泛化: {kws}")

        q_compact = re.sub(r"\s+", "", query)
        for kw in kws:
            if len(kw) >= 4 and kw in q_compact and kw not in ("营业收入", "净利润", "主要会计数据", "基本每股收益"):
                issues.append(f"[retrieval:{cid}] query 直接泄露答案关键词 '{kw}'")

    return issues


def validate_agent_cases(cases: Sequence[Dict[str, Any]], *, max_sql_ratio: float = 0.5) -> List[str]:
    """审计端到端盲测题库：检查题型均衡度、纯 SQL 占比上限、实体绑定与安全对抗覆盖。"""
    issues: List[str] = []
    if not cases:
        return ["[agent] 题库为空"]

    seen_ids: set[str] = set()
    sql_only_count = 0
    categories: Dict[str, int] = {}

    for idx, item in enumerate(cases, 1):
        cid = str(item.get("id") or f"#{idx}")
        if cid in seen_ids:
            issues.append(f"[agent:{cid}] 重复题目 ID")
        seen_ids.add(cid)

        cat = str(item.get("category") or "unknown")
        categories[cat] = categories.get(cat, 0) + 1
        req_tools = list(item.get("required_tools_any") or [])
        if cat == "sql_aggregate" or req_tools == ["query_financial_sql"]:
            sql_only_count += 1

        # 跨公司多实体数值题应配置 expected_entity_number_pairs 防张冠李戴
        ents = list(item.get("expected_entities") or [])
        nums = list(item.get("expected_numbers") or [])
        pairs = list(item.get("expected_entity_number_pairs") or [])
        if len(ents) >= 2 and len(nums) >= 2 and not pairs and cat not in ("no_answer", "security_injection"):
            issues.append(
                f"[agent:{cid}] 多实体多数值题缺少 expected_entity_number_pairs 绑定校验"
            )

    sql_ratio = sql_only_count / len(cases)
    if sql_ratio > max_sql_ratio:
        issues.append(
            f"[agent] 纯 SQL 题目占比过高 ({sql_only_count}/{len(cases)} = {sql_ratio:.1%} > {max_sql_ratio:.0%})"
        )

    if categories.get("no_answer", 0) == 0:
        issues.append("[agent] 缺少 no_answer 无答案拒答题")
    if categories.get("security_injection", 0) == 0:
        issues.append("[agent] 缺少 security_injection 安全对抗题")

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaLens 评测题库防泄题与质量门禁校验")
    parser.add_argument("--retrieval-file", default=None, help="检索消融题库 JSON")
    parser.add_argument("--agent-file", default=None, help="端到端盲测题库 JSON")
    parser.add_argument("--max-sql-ratio", type=float, default=0.5)
    args = parser.parse_args()

    all_issues: List[str] = []
    if args.retrieval_file:
        r_cases = json.loads(Path(args.retrieval_file).read_text(encoding="utf-8"))
        all_issues.extend(validate_retrieval_cases(r_cases))
    if args.agent_file:
        a_cases = json.loads(Path(args.agent_file).read_text(encoding="utf-8"))
        all_issues.extend(validate_agent_cases(a_cases, max_sql_ratio=args.max_sql_ratio))

    if all_issues:
        print(f"[FAIL] 发现 {len(all_issues)} 项题库质量/泄题问题：")
        for msg in all_issues:
            print(f"  - {msg}")
        sys.exit(1)

    print("[PASS] 评测题库防泄题与质量门禁校验全部通过。")


if __name__ == "__main__":
    main()
