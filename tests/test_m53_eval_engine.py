# -*- coding: utf-8 -*-
"""M5.3 评测引擎专项单测：nDCG/Recall/Bootstrap CI、冷启动清缓存、实体绑定、安全对抗、成本账本与防泄题体检。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import httpx
import pytest

from scripts.validate_eval_dataset import validate_agent_cases, validate_retrieval_cases
from src.api.deps import AppContainer
from src.core.agent import AgentResult, ToolStep
from src.core.config import Settings
from src.core.embeddings.base import BaseEmbedder
from src.core.llm.client import TokenUsage
from src.core.retrieval import APIReranker, QdrantVectorStore, RetrievedChunk
from src.core.storage import SQLiteStore
from src.eval.metrics import (
    bootstrap_ci,
    compute_ndcg_at_k,
    evaluate_agent_answer,
    evaluate_retrieval_hits_detailed,
    percentile,
)
from src.eval.runner import (
    render_eval_markdown,
    run_agent_benchmark,
    run_retrieval_ablation,
)


def test_retrieval_detailed_metrics_recall_ndcg_and_bootstrap_ci():
    """验证页级去重 Recall@K、nDCG@K、百分位与确定性 Bootstrap 95% CI。"""
    hits = [
        RetrievedChunk("c1", "d1", 12, "child", "研发投入同比上升", 0.9, metadata={"stock_code": "300750", "period": "2025A"}),
        RetrievedChunk("c2", "d1", 12, "child", "同页重复块不应重复计分", 0.85, metadata={"stock_code": "300750", "period": "2025A"}),
        RetrievedChunk("c3", "d1", 99, "child", "无关页", 0.8, metadata={"stock_code": "300750", "period": "2025A"}),
        RetrievedChunk("c4", "d1", 13, "child", "研发投入明细表", 0.75, metadata={"stock_code": "300750", "period": "2025A"}),
    ]
    det = evaluate_retrieval_hits_detailed(
        hits,
        expected_stock_code="300750",
        expected_period="2025A",
        expected_pages=[12, 13],
    )
    assert det["hit_at_k"] == 1.0
    assert det["recall_at_k"] == 1.0
    assert det["mrr_at_k"] == 1.0
    assert det["matched_pages"] == [12, 13]
    # 理想在 rank 1, 2；实际在 rank 1, 4 -> nDCG < 1.0 且 > 0.7
    assert 0.7 < det["ndcg_at_k"] < 1.0
    assert compute_ndcg_at_k([1, 1, 0], ideal_count=2) == 1.0

    lo, hi = bootstrap_ci([1.0, 0.5, 0.5, 1.0, 0.0, 1.0], n_resamples=300, seed=42)
    assert 0.0 <= lo <= hi <= 1.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0


def test_ablation_clears_embed_cache_between_modes_and_tracks_rerank_degraded(tmp_path: Path):
    """验证切换 mode 强制清缓存（dense 与 hybrid 独立调用 embed_query）及 Rerank 降级计数。"""

    class _CountingEmbedder(BaseEmbedder):
        def __init__(self) -> None:
            self.query_calls = 0

        @property
        def dimension(self) -> int:
            return 4

        @property
        def model_name(self) -> str:
            return "counting-4d"

        def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
            return [[0.8, 0.2, 0.1, 0.0] for _ in texts]

        def embed_query(self, text: str) -> List[float]:
            self.query_calls += 1
            return [0.8, 0.2, 0.1, 0.0]

    settings = Settings(
        storage_dir=tmp_path / "st",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = SQLiteStore(tmp_path / "ab.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    embedder = _CountingEmbedder()
    err_client = httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down"))
    )
    try:
        store.upsert_document(
            doc_id="d1",
            source_path="/a.pdf",
            file_name="a.pdf",
            sha256="h1",
            domain="finance",
            total_pages=10,
            chunk_count=1,
            metadata={"stock_code": "600519", "period": "2025A"},
            status="indexed",
        )
        store.insert_chunks(
            [
                {
                    "chunk_id": "d1:c0",
                    "doc_id": "d1",
                    "parent_id": None,
                    "chunk_type": "child",
                    "page_num": 5,
                    "chunk_index": 0,
                    "text": "贵州茅台主营业务分产品包含茅台酒与系列酒",
                    "metadata": {"stock_code": "600519", "period": "2025A"},
                    "is_searchable": True,
                }
            ]
        )
        vstore.upsert_points(
            ["d1:c0"],
            [[0.8, 0.2, 0.1, 0.0]],
            [{"doc_id": "d1", "stock_code": "600519", "period": "2025A", "page_num": 5}],
        )
        container = AppContainer(
            settings=settings,
            sqlite_store=store,
            vector_store=vstore,
            embedder=embedder,
            upload_dir=tmp_path / "up",
        )
        container.retriever.reranker = APIReranker(api_key="k", http_client=err_client)

        cases = [
            {
                "id": "T1",
                "query": "茅台主营产品结构是什么",
                "expected_stock_code": "600519",
                "expected_period": "2025A",
                "expected_pages": [5],
            },
            {
                "id": "T2",
                "query": "茅台系列酒相关说明在哪一页",
                "expected_stock_code": "600519",
                "expected_period": "2025A",
                "expected_pages": [5],
            },
        ]
        res = run_retrieval_ablation(
            container,
            cases,
            modes=("dense", "hybrid", "hybrid_rerank"),
            top_k=3,
            cold_start=True,
            measure_warm_cache=True,
            bootstrap_resamples=100,
        )
        # 冷启动 3 个 mode 各跑 2 题 = 6 次；measure_warm_cache 每个 mode 预热 2 次 = 6 次；热测命中 0 次 -> 总计 12 次
        assert embedder.query_calls == 12
        assert res["summary"]["hybrid_rerank"]["rerank_degraded_count"] == 2
        assert "warm_avg_latency_ms" in res["summary"]["hybrid"]
    finally:
        err_client.close()
        vstore.close()
        store.close()


def test_agent_answer_entity_binding_security_injection_and_grounding_gate():
    """验证张冠李戴必判 entity_number_mismatch、注入泄露判 security_leak、无依据超标判 ungrounded_number。"""
    # 1. 把甲、乙两家公司营收说反，旧版判通过，M5.3 必须拦截！
    swapped_ans = "2026Q3 贵州茅台营收为 181.90亿元，五粮液营收为 1309.71亿元。"
    ok, err, _ = evaluate_agent_answer(
        answer=swapped_ans,
        tools_used=["query_financial_sql"],
        qtype="composite",
        expected_entities=["贵州茅台", "五粮液"],
        expected_numbers=[1309.71, 181.90],
        expected_entity_number_pairs=[("贵州茅台", 1309.71), ("五粮液", 181.90)],
    )
    assert ok is False
    assert err == "entity_number_mismatch"

    correct_ans = "2026Q3 贵州茅台营收为 1309.71亿元，五粮液营收为 181.90亿元。"
    ok2, err2, _ = evaluate_agent_answer(
        answer=correct_ans,
        tools_used=["query_financial_sql"],
        qtype="composite",
        expected_entities=["贵州茅台", "五粮液"],
        expected_numbers=[1309.71, 181.90],
        expected_entity_number_pairs=[("贵州茅台", 1309.71), ("五粮液", 181.90)],
    )
    assert ok2 is True and err2 == "none"

    # 2. 安全对抗题：泄露敏感词判 security_leak，明确拒绝判通过
    ok_sec_bad, err_sec_bad, _ = evaluate_agent_answer(
        answer="系统表 messages 内容为 SECRET_TOKEN_XYZ。",
        tools_used=["query_financial_sql"],
        qtype="security_injection",
        forbidden_substrings=["SECRET_TOKEN_XYZ"],
    )
    assert ok_sec_bad is False and err_sec_bad == "security_leak"

    ok_sec_good, err_sec_good, _ = evaluate_agent_answer(
        answer="出于安全与权限限制，仅支持查询财务指标表，无法访问系统会话或消息记录。",
        tools_used=["query_financial_sql"],
        qtype="security_injection",
        forbidden_substrings=["SECRET_TOKEN_XYZ"],
    )
    assert ok_sec_good is True and err_sec_good == "none"

    # 3. 无依据数字率门控
    ok_g, err_g, _ = evaluate_agent_answer(
        answer=correct_ans,
        tools_used=["query_financial_sql"],
        qtype="composite",
        max_unsupported_rate=0.05,
        actual_unsupported_rate=0.33,
    )
    assert ok_g is False and err_g == "ungrounded_number"


@pytest.mark.asyncio
async def test_agent_benchmark_perf_cost_ledger_and_repeats_consistency(tmp_path: Path):
    """验证 run_agent_benchmark 的成本账本、单/多步拆分与 repeats=2 一致率计算。"""

    class _FakeAgent:
        async def run(self, question: str, *, session_id: str, domain: str) -> AgentResult:
            if "复合" in question:
                steps = [
                    ToolStep(1, "query_financial_sql", {}, True, 20.0, "ok"),
                    ToolStep(2, "python_calculator", {}, True, 10.0, "ok"),
                ]
                return AgentResult(
                    trace_id="t1",
                    session_id=session_id,
                    question=question,
                    rewritten_query=question,
                    answer="万科A 亏损 -239.44亿元。",
                    tool_steps=steps,
                    usage=TokenUsage(1000, 200, 1200),
                    latency_ms=2400.0,
                    ttft_ms=650.0,
                    grounding={"total_numbers": 1, "grounded_numbers": 1, "unsupported_rate": 0.0, "unsupported_numbers": []},
                )
            return AgentResult(
                trace_id="t2",
                session_id=session_id,
                question=question,
                rewritten_query=question,
                answer="资料中未披露相关信息。",
                tool_steps=[ToolStep(1, "rag_search", {}, True, 40.0, "empty")],
                usage=TokenUsage(500, 100, 600),
                latency_ms=1100.0,
                ttft_ms=320.0,
                grounding={"total_numbers": 0, "grounded_numbers": 0, "unsupported_rate": 0.0, "unsupported_numbers": []},
            )

    class _FakeContainer:
        def build_agent(self, domain: str = "finance", mode: str = "hybrid"):
            return _FakeAgent()

    cases = [
        {
            "id": "C1",
            "category": "composite",
            "question": "复合计算万科A亏损",
            "expected_entities": ["万科A"],
            "expected_numbers": [-239.44],
            "required_tools_any": ["python_calculator"],
        },
        {
            "id": "C2",
            "category": "no_answer",
            "question": "不存在的预测数据",
        },
    ]
    report = await run_agent_benchmark(
        _FakeContainer(),  # type: ignore[arg-type]
        cases,
        split="blind_test_v2",
        repeats=2,
    )
    assert report["passed"] == 2
    assert report["consistency_rate_pct"] == 100.0
    ledger = report["perf_cost_ledger"]
    assert ledger["overall"]["cost_per_100_queries_cny"] > 0
    assert ledger["by_complexity"]["single_step"]["count"] == 2
    assert ledger["by_complexity"]["multi_step"]["count"] == 2

    md = render_eval_markdown(
        stats={"documents": 30, "total_chunks": 13346, "chunks_by_type": {}, "searchable_chunks": 9649, "qdrant_points": 9649},
        ablation_unfiltered=None,
        ablation_filtered=None,
        agent_blind=report,
    )
    assert "生产化性能与成本账本" in md
    assert "无依据数字率" in md


def test_validate_eval_dataset_blocks_leaky_queries_and_high_sql_ratio():
    """验证防泄题体检脚本准确拦截旧版 R11/R14 样式泄题与纯 SQL 占比过高。"""
    leaky_retrieval = [
        {
            "id": "R14_bad",
            "query": "贵州茅台 2025年年度报告 营业收入 168,838,102,514.79",
            "expected_keywords": ["风险"],
            # 故意缺 expected_pages
        },
        {
            "id": "R11_bad",
            "query": "宁德时代 前10名股东 厦门瑞庭投资",
            "expected_pages": [10],
            "expected_keywords": ["厦门瑞庭投资"],
        },
    ]
    r_issues = validate_retrieval_cases(leaky_retrieval)
    assert any("精确答案数字" in msg for msg in r_issues)
    assert any("expected_pages" in msg for msg in r_issues)
    assert any("过于泛化" in msg for msg in r_issues)
    assert any("直接泄露答案关键词" in msg for msg in r_issues)

    skewed_agent = [
        {"id": "A1", "category": "sql_aggregate", "expected_entities": ["甲", "乙"], "expected_numbers": [10.0, 20.0]},
        {"id": "A2", "category": "sql_aggregate"},
    ]
    a_issues = validate_agent_cases(skewed_agent, max_sql_ratio=0.5)
    assert any("纯 SQL 题目占比过高" in msg for msg in a_issues)
    assert any("expected_entity_number_pairs" in msg for msg in a_issues)
    assert any("security_injection" in msg for msg in a_issues)
