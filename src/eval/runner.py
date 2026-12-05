# -*- coding: utf-8 -*-
"""无泄露评测执行器：严格复用线上 HybridRetriever 与 AgentEngine，输出 Markdown 与 JSON 消融报告。"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.api.deps import AppContainer
from src.core.retrieval import RetrievalMode

from .metrics import (
    AgentCaseResult,
    RetrievalCaseResult,
    evaluate_agent_answer,
    evaluate_retrieval_hits,
)


def run_retrieval_ablation(
    container: AppContainer,
    cases: Sequence[Dict[str, Any]],
    *,
    modes: Sequence[RetrievalMode] = ("bm25", "dense", "hybrid", "hybrid_rerank"),
    top_k: int = 5,
    use_metadata_filter: bool = False,
) -> Dict[str, Any]:
    """在真实全量索引上对比 4 种检索模式的 Hit@K、MRR@K 与平均延迟。"""
    container.retriever.refresh_bm25()
    summary_by_mode: Dict[str, Dict[str, Any]] = {}
    details_by_mode: Dict[str, List[Dict[str, Any]]] = {}

    for mode in modes:
        mode_results: List[RetrievalCaseResult] = []
        for item in cases:
            filters = None
            if use_metadata_filter:
                filters = {}
                if item.get("expected_stock_code"):
                    filters["stock_code"] = item["expected_stock_code"]
                if item.get("expected_period"):
                    filters["period"] = item["expected_period"]

            t0 = time.perf_counter()
            hits = container.retriever.search(
                item["query"],
                top_k=top_k,
                filters=filters or None,
                mode=mode,
                expand_parent=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hit, mrr, rank = evaluate_retrieval_hits(
                hits,
                expected_stock_code=item.get("expected_stock_code"),
                expected_period=item.get("expected_period"),
                expected_keywords=item.get("expected_keywords", ()),
                expected_pages=item.get("expected_pages", ()),
            )
            mode_results.append(
                RetrievalCaseResult(
                    case_id=item["id"],
                    query=item["query"],
                    category=item.get("category", "general"),
                    mode=mode,
                    hit_at_k=hit,
                    mrr_at_k=mrr,
                    matched_rank=rank,
                    latency_ms=round(elapsed_ms, 1),
                )
            )

        n = max(1, len(mode_results))
        summary_by_mode[mode] = {
            "mode": mode,
            "cases": len(mode_results),
            "hit_at_k": round(sum(r.hit_at_k for r in mode_results) * 100.0 / n, 2),
            "mrr_at_k": round(sum(r.mrr_at_k for r in mode_results) / n, 4),
            "avg_latency_ms": round(sum(r.latency_ms for r in mode_results) / n, 1),
        }
        details_by_mode[mode] = [r.__dict__ for r in mode_results]

    return {
        "top_k": top_k,
        "use_metadata_filter": use_metadata_filter,
        "qdrant_points": container.vector_store.count(),
        "summary": summary_by_mode,
        "details": details_by_mode,
    }


async def run_agent_benchmark(
    container: AppContainer,
    cases: Sequence[Dict[str, Any]],
    *,
    split: str = "blind_test",
    domain: str = "finance",
    mode: RetrievalMode = "hybrid",
) -> Dict[str, Any]:
    """严格调用线上同一套 AgentEngine 执行端到端盲测评测（含多轮对话）。"""
    agent = container.build_agent(domain=domain, mode=mode)
    results: List[AgentCaseResult] = []
    # 多轮用例通过 session_group 共享隔离的临时 session_id
    group_sessions: Dict[str, str] = {}

    for item in cases:
        cid = item["id"]
        q = item["question"]
        grp = item.get("session_group")
        if grp:
            sid = group_sessions.setdefault(grp, f"eval_{split}_{grp}_{uuid.uuid4().hex[:6]}")
        else:
            sid = f"eval_{split}_{cid}_{uuid.uuid4().hex[:6]}"

        try:
            res = await agent.run(q, session_id=sid, domain=domain)
            tools_used = [s.tool_name for s in res.tool_steps]
            passed, err_type, reason = evaluate_agent_answer(
                answer=res.answer,
                tools_used=tools_used,
                qtype=item.get("category", "fact"),
                expected_entities=item.get("expected_entities", ()),
                expected_numbers=item.get("expected_numbers", ()),
                required_tools_any=item.get("required_tools_any", ()),
                forbidden_substrings=item.get("forbidden_substrings", ()),
            )
            results.append(
                AgentCaseResult(
                    case_id=cid,
                    category=item.get("category", "fact"),
                    split=split,
                    question=q,
                    passed=passed,
                    error_type=err_type,
                    reason=reason,
                    tools_used=tools_used,
                    latency_ms=res.latency_ms,
                    total_tokens=res.usage.total_tokens,
                    answer_preview=res.answer.replace("\n", " ")[:220],
                )
            )
        except Exception as exc:
            results.append(
                AgentCaseResult(
                    case_id=cid,
                    category=item.get("category", "fact"),
                    split=split,
                    question=q,
                    passed=False,
                    error_type="runtime_error",
                    reason=f"{type(exc).__name__}: {exc}",
                )
            )

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    by_err: Dict[str, int] = defaultdict(int)
    for r in results:
        by_cat[r.category]["total"] += 1
        if r.passed:
            by_cat[r.category]["passed"] += 1
        else:
            by_err[r.error_type] += 1

    return {
        "split": split,
        "mode": mode,
        "total": total,
        "passed": passed_cnt,
        "accuracy_pct": round(passed_cnt * 100.0 / max(1, total), 2),
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / max(1, total), 1),
        "total_tokens": sum(r.total_tokens for r in results),
        "by_category": dict(by_cat),
        "error_breakdown": dict(by_err),
        "details": [r.__dict__ for r in results],
    }


def render_eval_markdown(
    *,
    stats: Dict[str, Any],
    ablation_unfiltered: Optional[Dict[str, Any]],
    ablation_filtered: Optional[Dict[str, Any]],
    agent_blind: Optional[Dict[str, Any]],
) -> str:
    lines = [
        "# AlphaLens 无泄露离线评测与消融实验报告",
        "",
        "## 一、语料与索引规模（实测）",
        "",
        f"- 已入库文档数：**{stats.get('documents', 0)}** 份（多公司多期完整财报 PDF）",
        f"- 总分块数：**{stats.get('total_chunks', 0)}**（分布：`{stats.get('chunks_by_type', {})}`）",
        f"- 可检索块数 / Qdrant 向量点数：**{stats.get('searchable_chunks', 0)}**",
        "- 评测纪律：严格调用线上同一套 `HybridRetriever` 与 `AgentEngine` 入口，无评测专属 Prompt，无 Few-shot 泄题，代码硬算指标。",
        "",
    ]

    if ablation_unfiltered:
        lines.extend(
            [
                f"## 二、检索层四模式消融实验（全库无过滤 · {ablation_unfiltered['qdrant_points']} 向量池，Top-{ablation_unfiltered['top_k']}）",
                "",
                "| 检索模式 | 题数 | Hit@5 | MRR@5 | 平均检索耗时 (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for m, s in ablation_unfiltered["summary"].items():
            lines.append(
                f"| `{m}` | {s['cases']} | {s['hit_at_k']:.2f}% | {s['mrr_at_k']:.4f} | {s['avg_latency_ms']:.1f} |"
            )
        lines.append("")

    if ablation_filtered:
        lines.extend(
            [
                f"## 三、检索层四模式消融实验（带 Metadata 过滤 · Top-{ablation_filtered['top_k']}）",
                "",
                "| 检索模式 | 题数 | Hit@5 | MRR@5 | 平均检索耗时 (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for m, s in ablation_filtered["summary"].items():
            lines.append(
                f"| `{m}` | {s['cases']} | {s['hit_at_k']:.2f}% | {s['mrr_at_k']:.4f} | {s['avg_latency_ms']:.1f} |"
            )
        lines.append("")

    if agent_blind:
        lines.extend(
            [
                f"## 四、端到端 Agent 盲测集评测（`{agent_blind['split']}` · 线上同链路）",
                "",
                f"- **总通过率**：**{agent_blind['passed']} / {agent_blind['total']} ({agent_blind['accuracy_pct']:.2f}%)**",
                f"- **平均端到端耗时**：{agent_blind['avg_latency_ms']:.1f} ms | **总 Token 消耗**：{agent_blind['total_tokens']}",
                f"- **错误归因分布**：`{agent_blind['error_breakdown'] or '无'}`",
                "",
                "### 分类别通过率",
                "",
                "| 题目类别 | 通过 / 总数 | 通过率 |",
                "|---|---:|---:|",
            ]
        )
        for cat, info in agent_blind["by_category"].items():
            pct = info["passed"] * 100.0 / max(1, info["total"])
            lines.append(f"| `{cat}` | {info['passed']} / {info['total']} | {pct:.1f}% |")
        lines.extend(
            [
                "",
                "### 逐题明细",
                "",
                "| ID | 类别 | 结果 | 工具链 | 耗时(ms) | 归因说明 |",
                "|---|---|---|---|---:|---|",
            ]
        )
        for r in agent_blind["details"]:
            mark = "✅" if r["passed"] else f"❌ `{r['error_type']}`"
            tools_str = " → ".join(r["tools_used"]) if r["tools_used"] else "直出"
            lines.append(
                f"| {r['case_id']} | `{r['category']}` | {mark} | {tools_str} | {r['latency_ms']:.0f} | {r['reason']} |"
            )
        lines.append("")

    return "\n".join(lines)
