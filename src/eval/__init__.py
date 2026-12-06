# -*- coding: utf-8 -*-
"""AlphaLens 评测模块（检索消融、端到端 Agent 盲测与抽取层独立金标评测）。"""
from .extraction_eval import (
    EVAL_FIELDS,
    evaluate_extraction_against_gold,
    load_predicted_metrics_from_db,
    render_extraction_eval_markdown,
)
from .metrics import (
    AgentCaseResult,
    RetrievalCaseResult,
    bootstrap_ci,
    compute_ndcg_at_k,
    estimate_cost_cny,
    evaluate_agent_answer,
    evaluate_retrieval_hits,
    evaluate_retrieval_hits_detailed,
    extract_numbers,
    number_matches_any,
    percentile,
)
from .runner import render_eval_markdown, run_agent_benchmark, run_retrieval_ablation

__all__ = [
    "EVAL_FIELDS",
    "AgentCaseResult",
    "RetrievalCaseResult",
    "bootstrap_ci",
    "compute_ndcg_at_k",
    "estimate_cost_cny",
    "evaluate_agent_answer",
    "evaluate_extraction_against_gold",
    "evaluate_retrieval_hits",
    "evaluate_retrieval_hits_detailed",
    "extract_numbers",
    "load_predicted_metrics_from_db",
    "number_matches_any",
    "percentile",
    "render_eval_markdown",
    "render_extraction_eval_markdown",
    "run_agent_benchmark",
    "run_retrieval_ablation",
]
