# -*- coding: utf-8 -*-
"""无泄露评测执行器：冷/热缓存公平消融、nDCG/Recall/Bootstrap CI、重复稳定性与成本账本。"""
from __future__ import annotations

import math
import time
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from src.api.deps import AppContainer
from src.core.retrieval import RetrievalMode

from .metrics import (
    AgentCaseResult,
    RetrievalCaseResult,
    bootstrap_ci,
    estimate_cost_cny,
    evaluate_agent_answer,
    evaluate_retrieval_hits_detailed,
    percentile,
)


def run_retrieval_ablation(
    container: AppContainer,
    cases: Sequence[Dict[str, Any]],
    *,
    modes: Sequence[RetrievalMode] = ("bm25", "dense", "hybrid", "hybrid_rerank"),
    top_k: int = 5,
    use_metadata_filter: bool = False,
    cold_start: bool = True,
    measure_warm_cache: bool = False,
    bootstrap_resamples: int = 500,
) -> Dict[str, Any]:
    """在真实全量索引上公平对比多种检索模式的 Hit/Recall/MRR/nDCG、冷热延迟与 Rerank 降级次数。"""
    container.retriever.refresh_bm25()
    summary_by_mode: Dict[str, Dict[str, Any]] = {}
    details_by_mode: Dict[str, List[Dict[str, Any]]] = {}

    for mode in modes:
        # 每个模式启动前强制清空 Query Embedding LRU 缓存，杜绝跨模式蹭缓存失真
        container.retriever.clear_embed_cache()
        mode_results: List[RetrievalCaseResult] = []
        rerank_degraded_count = 0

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
                use_embed_cache=not cold_start,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            degraded = any(bool(getattr(h, "rerank_degraded", False)) for h in hits) or bool(
                (container.retriever.last_search_meta or {}).get("rerank_degraded", False)
            )
            if degraded:
                rerank_degraded_count += 1

            det = evaluate_retrieval_hits_detailed(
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
                    hit_at_k=det["hit_at_k"],
                    recall_at_k=det["recall_at_k"],
                    mrr_at_k=det["mrr_at_k"],
                    ndcg_at_k=det["ndcg_at_k"],
                    matched_rank=det["matched_rank"],
                    latency_ms=round(elapsed_ms, 1),
                    rerank_degraded=degraded,
                )
            )

        warm_stats: Dict[str, float] = {}
        if measure_warm_cache and cases:
            container.retriever.clear_embed_cache()
            # 第 1 遍预热缓存（仅需填充 Query Embedding LRU，避免 hybrid_rerank 预热阶段无效调用外部 Rerank API）
            warm_preheat_mode: RetrievalMode = "dense" if mode == "hybrid_rerank" else mode
            for item in cases:
                filters = None
                if use_metadata_filter:
                    filters = {}
                    if item.get("expected_stock_code"):
                        filters["stock_code"] = item["expected_stock_code"]
                    if item.get("expected_period"):
                        filters["period"] = item["expected_period"]
                container.retriever.search(
                    item["query"],
                    top_k=top_k,
                    filters=filters or None,
                    mode=warm_preheat_mode,
                    expand_parent=True,
                    use_embed_cache=True,
                )
            # 第 2 遍实测纯缓存命中延迟
            warm_latencies: List[float] = []
            for item in cases:
                filters = None
                if use_metadata_filter:
                    filters = {}
                    if item.get("expected_stock_code"):
                        filters["stock_code"] = item["expected_stock_code"]
                    if item.get("expected_period"):
                        filters["period"] = item["expected_period"]
                tw0 = time.perf_counter()
                container.retriever.search(
                    item["query"],
                    top_k=top_k,
                    filters=filters or None,
                    mode=mode,
                    expand_parent=True,
                    use_embed_cache=True,
                )
                warm_latencies.append((time.perf_counter() - tw0) * 1000.0)
            warm_stats = {
                "warm_avg_latency_ms": round(sum(warm_latencies) / len(warm_latencies), 1),
                "warm_p50_ms": percentile(warm_latencies, 50),
                "warm_p95_ms": percentile(warm_latencies, 95),
            }

        n = max(1, len(mode_results))
        latencies = [r.latency_ms for r in mode_results]
        mrr_vals = [r.mrr_at_k for r in mode_results]
        ci_lo, ci_hi = bootstrap_ci(mrr_vals, n_resamples=bootstrap_resamples)

        mode_summary: Dict[str, Any] = {
            "mode": mode,
            "cases": len(mode_results),
            "hit_at_k": round(sum(r.hit_at_k for r in mode_results) * 100.0 / n, 2),
            "recall_at_k": round(sum(r.recall_at_k for r in mode_results) * 100.0 / n, 2),
            "mrr_at_k": round(sum(mrr_vals) / n, 4),
            "mrr_ci95": [ci_lo, ci_hi],
            "ndcg_at_k": round(sum(r.ndcg_at_k for r in mode_results) / n, 4),
            "avg_latency_ms": round(sum(latencies) / n, 1),
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
            "rerank_degraded_count": rerank_degraded_count,
            "cold_start": cold_start,
        }
        mode_summary.update(warm_stats)
        summary_by_mode[mode] = mode_summary
        details_by_mode[mode] = [r.__dict__ for r in mode_results]
        print(
            f"  [Ablation:{'filtered' if use_metadata_filter else 'unfiltered'}] "
            f"{mode:<14} Hit={mode_summary['hit_at_k']:.2f}% Recall={mode_summary['recall_at_k']:.2f}% "
            f"MRR={mode_summary['mrr_at_k']:.4f} nDCG={mode_summary['ndcg_at_k']:.4f} "
            f"P50={mode_summary['p50_latency_ms']:.0f}ms deg={rerank_degraded_count}",
            flush=True,
        )

    return {
        "top_k": top_k,
        "use_metadata_filter": use_metadata_filter,
        "cold_start": cold_start,
        "measure_warm_cache": measure_warm_cache,
        "sqlite_searchable_chunks": container.sqlite_store.get_stats().get("searchable_chunks", 0),
        "qdrant_points": container.vector_store.count(),
        "summary": summary_by_mode,
        "details": details_by_mode,
    }


def _summarize_perf_bucket(items: Sequence[AgentCaseResult]) -> Dict[str, Any]:
    if not items:
        return {
            "count": 0,
            "ttft_p50_ms": 0.0,
            "ttft_p95_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "avg_tool_steps": 0.0,
            "avg_tokens_per_query": 0.0,
            "cost_per_100_queries_cny": 0.0,
            "avg_unsupported_number_rate": 0.0,
        }
    n = len(items)
    ttfts = [r.ttft_ms for r in items if r.ttft_ms > 0]
    lats = [r.latency_ms for r in items]
    total_cost = sum(r.est_cost_cny for r in items)
    unsup_rates = [r.unsupported_number_rate for r in items]
    return {
        "count": n,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "latency_p50_ms": percentile(lats, 50),
        "latency_p95_ms": percentile(lats, 95),
        "avg_tool_steps": round(sum(len(r.tools_used) for r in items) / n, 2),
        "avg_tokens_per_query": round(sum(r.total_tokens for r in items) / n, 1),
        "cost_per_100_queries_cny": round(total_cost / n * 100.0, 4),
        "avg_unsupported_number_rate": round(sum(unsup_rates) / n, 4),
    }


async def run_agent_benchmark(
    container: AppContainer,
    cases: Sequence[Dict[str, Any]],
    *,
    split: str = "blind_test",
    domain: str = "finance",
    mode: RetrievalMode = "hybrid",
    repeats: int = 1,
) -> Dict[str, Any]:
    """严格调用线上同一套 AgentEngine 执行端到端盲测评测，产出延迟/成本账本与多轮稳定性统计。"""
    agent = container.build_agent(domain=domain, mode=mode)
    rounds = max(1, int(repeats))
    all_round_results: List[List[AgentCaseResult]] = []

    for round_idx in range(rounds):
        round_results: List[AgentCaseResult] = []
        group_sessions: Dict[str, str] = {}

        for idx, item in enumerate(cases, 1):
            cid = item["id"]
            q = item["question"]
            grp = item.get("session_group")
            if grp:
                sid = group_sessions.setdefault(
                    grp, f"eval_{split}_r{round_idx}_{grp}_{uuid.uuid4().hex[:6]}"
                )
            else:
                sid = f"eval_{split}_r{round_idx}_{cid}_{uuid.uuid4().hex[:6]}"

            try:
                res = await agent.run(q, session_id=sid, domain=domain)
                tools_used = [s.tool_name for s in res.tool_steps]
                tool_outputs_text = "\n".join(s.result_preview for s in res.tool_steps)
                grounding = res.grounding or {}
                unsup_rate = float(grounding.get("unsupported_rate", 0.0))
                unsup_nums = list(grounding.get("unsupported_numbers", []))

                passed, err_type, reason = evaluate_agent_answer(
                    answer=res.answer,
                    tools_used=tools_used,
                    qtype=item.get("category", "fact"),
                    expected_entities=item.get("expected_entities", ()),
                    expected_numbers=item.get("expected_numbers", ()),
                    expected_entity_number_pairs=item.get("expected_entity_number_pairs", ()),
                    required_tools_any=item.get("required_tools_any", ()),
                    forbidden_substrings=item.get("forbidden_substrings", ()),
                    forbidden_tool_outputs=item.get("forbidden_tool_outputs", ()),
                    tool_outputs_text=tool_outputs_text,
                    max_unsupported_rate=item.get("max_unsupported_rate"),
                    actual_unsupported_rate=unsup_rate,
                )
                est_cost = estimate_cost_cny(
                    res.usage.prompt_tokens, res.usage.completion_tokens
                )
                round_results.append(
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
                        ttft_ms=res.ttft_ms,
                        prompt_tokens=res.usage.prompt_tokens,
                        completion_tokens=res.usage.completion_tokens,
                        total_tokens=res.usage.total_tokens,
                        est_cost_cny=est_cost,
                        unsupported_number_rate=unsup_rate,
                        unsupported_numbers=unsup_nums,
                        answer_preview=res.answer.replace("\n", " ")[:220],
                    )
                )
            except Exception as exc:
                round_results.append(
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
            if idx % 10 == 0 or idx == len(cases):
                cur_ok = sum(1 for r in round_results if r.passed)
                print(
                    f"  [Agent:{split} r{round_idx + 1}] 进度 {idx}/{len(cases)} | 当前通过 {cur_ok}/{idx}",
                    flush=True,
                )
        all_round_results.append(round_results)

    # 主展示轮取最后一轮，同时汇总全部轮次的稳定性与成本账本
    primary_results = all_round_results[-1] if all_round_results else []
    flat_results = [r for rr in all_round_results for r in rr]

    total = len(primary_results)
    passed_cnt = sum(1 for r in primary_results if r.passed)
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    by_err: Dict[str, int] = defaultdict(int)
    for r in primary_results:
        by_cat[r.category]["total"] += 1
        if r.passed:
            by_cat[r.category]["passed"] += 1
        else:
            by_err[r.error_type] += 1

    single_step_items = [r for r in flat_results if len(r.tools_used) <= 1]
    multi_step_items = [r for r in flat_results if len(r.tools_used) >= 2]
    perf_cost_ledger = {
        "overall": _summarize_perf_bucket(flat_results),
        "by_complexity": {
            "single_step": _summarize_perf_bucket(single_step_items),
            "multi_step": _summarize_perf_bucket(multi_step_items),
        },
    }

    round_accs = [
        round(sum(1 for r in rr if r.passed) * 100.0 / max(1, len(rr)), 2)
        for rr in all_round_results
    ]
    mean_acc = round(sum(round_accs) / max(1, len(round_accs)), 2)
    acc_std = (
        round(
            math.sqrt(sum((a - mean_acc) ** 2 for a in round_accs) / len(round_accs)),
            2,
        )
        if len(round_accs) > 1
        else 0.0
    )

    consistency_rate_pct = 100.0
    if rounds > 1 and cases:
        consistent = 0
        for idx in range(len(cases)):
            outcomes = {rr[idx].passed for rr in all_round_results if idx < len(rr)}
            if len(outcomes) == 1:
                consistent += 1
        consistency_rate_pct = round(consistent * 100.0 / len(cases), 2)

    return {
        "split": split,
        "mode": mode,
        "repeats": rounds,
        "total": total,
        "passed": passed_cnt,
        "accuracy_pct": round(passed_cnt * 100.0 / max(1, total), 2),
        "mean_accuracy_pct": mean_acc,
        "accuracy_std_pct": acc_std,
        "round_accuracies": round_accs,
        "consistency_rate_pct": consistency_rate_pct,
        "avg_latency_ms": round(
            sum(r.latency_ms for r in primary_results) / max(1, total), 1
        ),
        "total_tokens": sum(r.total_tokens for r in primary_results),
        "est_total_cost_cny": round(sum(r.est_cost_cny for r in primary_results), 5),
        "avg_unsupported_number_rate": perf_cost_ledger["overall"][
            "avg_unsupported_number_rate"
        ],
        "perf_cost_ledger": perf_cost_ledger,
        "by_category": dict(by_cat),
        "error_breakdown": dict(by_err),
        "details": [r.__dict__ for r in primary_results],
    }


def _render_ablation_section(title: str, data: Dict[str, Any]) -> List[str]:
    lines = [
        f"## {title}（Top-{data['top_k']} · {'冷启动无缓存' if data.get('cold_start', True) else '含缓存'}）",
        "",
        "| 检索模式 | 题数 | Hit@K | Recall@K | MRR@K (95% CI) | nDCG@K | P50 / P95 (ms) | Rerank降级 |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    has_warm = False
    for m, s in data["summary"].items():
        ci = s.get("mrr_ci95") or [s["mrr_at_k"], s["mrr_at_k"]]
        if "warm_avg_latency_ms" in s:
            has_warm = True
        lines.append(
            f"| `{m}` | {s['cases']} | {s['hit_at_k']:.2f}% | {s.get('recall_at_k', s['hit_at_k']):.2f}% | "
            f"{s['mrr_at_k']:.4f} `[{ci[0]:.3f}, {ci[1]:.3f}]` | {s.get('ndcg_at_k', 0.0):.4f} | "
            f"{s.get('p50_latency_ms', s['avg_latency_ms']):.1f} / {s.get('p95_latency_ms', s['avg_latency_ms']):.1f} | "
            f"{s.get('rerank_degraded_count', 0)} |"
        )
    lines.append("")

    if has_warm:
        lines.extend(
            [
                "### 冷启动 vs 热缓存延迟对照",
                "",
                "| 检索模式 | 冷启动 Avg (ms) | 热缓存 Avg (ms) | 热缓存 P50 / P95 (ms) |",
                "|---|---:|---:|---:|",
            ]
        )
        for m, s in data["summary"].items():
            if "warm_avg_latency_ms" in s:
                lines.append(
                    f"| `{m}` | {s['avg_latency_ms']:.1f} | {s['warm_avg_latency_ms']:.1f} | "
                    f"{s['warm_p50_ms']:.1f} / {s['warm_p95_ms']:.1f} |"
                )
        lines.append("")
    return lines


def render_eval_markdown(
    *,
    stats: Dict[str, Any],
    ablation_unfiltered: Optional[Dict[str, Any]],
    ablation_filtered: Optional[Dict[str, Any]],
    agent_blind: Optional[Dict[str, Any]],
) -> str:
    q_points = (
        ablation_unfiltered["qdrant_points"]
        if ablation_unfiltered
        else (ablation_filtered["qdrant_points"] if ablation_filtered else stats.get("qdrant_points", 0))
    )
    lines = [
        "# AlphaLens 无泄露离线评测与性能成本报告",
        "",
        "## 一、语料与索引规模（严格分列统计）",
        "",
        f"- 已入库文档数：**{stats.get('documents', 0)}** 份",
        f"- 总分块数：**{stats.get('total_chunks', 0)}**（分布：`{stats.get('chunks_by_type', {})}`）",
        f"- SQLite 可检索块数：**{stats.get('searchable_chunks', 0)}** | Qdrant 向量点数：**{q_points}**",
        "- 评测纪律：严格复用线上 `HybridRetriever` 与 `AgentEngine`，无评测专属 Prompt，切换检索模式前强制清空缓存。",
        "",
    ]

    if ablation_unfiltered:
        lines.extend(
            _render_ablation_section(
                f"二、检索层四模式消融实验（全库无过滤 · {ablation_unfiltered['qdrant_points']} 向量池）",
                ablation_unfiltered,
            )
        )

    if ablation_filtered:
        lines.extend(
            _render_ablation_section(
                "三、检索层四模式消融实验（带 Metadata 过滤）",
                ablation_filtered,
            )
        )

    if agent_blind:
        ledger = agent_blind.get("perf_cost_ledger") or {}
        ov = ledger.get("overall") or {}
        by_cx = ledger.get("by_complexity") or {}
        s_cx = by_cx.get("single_step") or {}
        m_cx = by_cx.get("multi_step") or {}

        lines.extend(
            [
                f"## 四、端到端 Agent 盲测集评测（`{agent_blind['split']}` · repeats={agent_blind.get('repeats', 1)}）",
                "",
                f"- **总通过率**：**{agent_blind['passed']} / {agent_blind['total']} ({agent_blind['accuracy_pct']:.2f}%)**",
            ]
        )
        if agent_blind.get("repeats", 1) > 1:
            lines.append(
                f"- **多轮稳定性**：均值 {agent_blind['mean_accuracy_pct']:.2f}% ± {agent_blind['accuracy_std_pct']:.2f}% "
                f"| 题目一致率 {agent_blind['consistency_rate_pct']:.2f}%"
            )
        lines.extend(
            [
                f"- **无依据数字率（Answer Grounding）**：**{agent_blind.get('avg_unsupported_number_rate', 0.0) * 100:.2f}%**",
                f"- **错误归因分布**：`{agent_blind['error_breakdown'] or '无'}`",
                "",
                "### 生产化性能与成本账本",
                "",
                "| 复杂度分组 | 样本数 | TTFT P50 / P95 (ms) | 总耗时 P50 / P95 (ms) | 平均工具步数 | 每 100 题估算成本 (元) |",
                "|---|---:|---:|---:|---:|---:|",
                f"| 全部请求 | {ov.get('count', 0)} | {ov.get('ttft_p50_ms', 0):.1f} / {ov.get('ttft_p95_ms', 0):.1f} | "
                f"{ov.get('latency_p50_ms', 0):.1f} / {ov.get('latency_p95_ms', 0):.1f} | "
                f"{ov.get('avg_tool_steps', 0):.2f} | ¥{ov.get('cost_per_100_queries_cny', 0):.4f} |",
                f"| 单步/直出 (≤1步) | {s_cx.get('count', 0)} | {s_cx.get('ttft_p50_ms', 0):.1f} / {s_cx.get('ttft_p95_ms', 0):.1f} | "
                f"{s_cx.get('latency_p50_ms', 0):.1f} / {s_cx.get('latency_p95_ms', 0):.1f} | "
                f"{s_cx.get('avg_tool_steps', 0):.2f} | ¥{s_cx.get('cost_per_100_queries_cny', 0):.4f} |",
                f"| 多步复合 (≥2步) | {m_cx.get('count', 0)} | {m_cx.get('ttft_p50_ms', 0):.1f} / {m_cx.get('ttft_p95_ms', 0):.1f} | "
                f"{m_cx.get('latency_p50_ms', 0):.1f} / {m_cx.get('latency_p95_ms', 0):.1f} | "
                f"{m_cx.get('avg_tool_steps', 0):.2f} | ¥{m_cx.get('cost_per_100_queries_cny', 0):.4f} |",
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
                "### 逐题明细与 Bad Case 归因",
                "",
                "| ID | 类别 | 结果 | 工具链 | TTFT / 总耗时(ms) | 无依据率 | 归因说明 |",
                "|---|---|---|---|---:|---:|---|",
            ]
        )
        for r in agent_blind["details"]:
            mark = "✅" if r["passed"] else f"❌ `{r['error_type']}`"
            tools_str = " → ".join(r["tools_used"]) if r["tools_used"] else "直出"
            lines.append(
                f"| {r['case_id']} | `{r['category']}` | {mark} | {tools_str} | "
                f"{r.get('ttft_ms', 0):.0f} / {r['latency_ms']:.0f} | "
                f"{r.get('unsupported_number_rate', 0.0) * 100:.1f}% | {r['reason']} |"
            )
        lines.append("")

    return "\n".join(lines)
