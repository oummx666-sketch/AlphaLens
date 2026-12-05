# -*- coding: utf-8 -*-
from src.core.retrieval import RetrievedChunk
from src.eval.metrics import (
    evaluate_agent_answer,
    evaluate_retrieval_hits,
    extract_numbers,
    number_matches_any,
)


def test_retrieval_metrics_hit_and_mrr():
    hits = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            page_num=1,
            chunk_type="child",
            text="其他公司无关内容",
            score=0.9,
            metadata={"stock_code": "000858", "period": "2025A"},
        ),
        RetrievedChunk(
            chunk_id="c2",
            doc_id="d2",
            page_num=23,
            chunk_type="child",
            text="本公司可能面对的风险包括宏观经济风险、安全风险、舆情风险、环境保护风险。",
            score=0.8,
            metadata={"stock_code": "600519", "period": "2025A"},
        ),
    ]
    hit, mrr, rank = evaluate_retrieval_hits(
        hits,
        expected_stock_code="600519",
        expected_period="2025A",
        expected_keywords=["宏观经济风险", "环境保护风险"],
    )
    assert hit == 1.0
    assert mrr == 0.5
    assert rank == 2

    # 报告期不匹配必须判未命中（防串期）
    hit_wrong, mrr_wrong, rank_wrong = evaluate_retrieval_hits(
        hits,
        expected_stock_code="600519",
        expected_period="2026Q3",
        expected_keywords=["宏观经济风险"],
    )
    assert hit_wrong == 0.0
    assert mrr_wrong == 0.0
    assert rank_wrong is None


def test_agent_objective_evaluator_numbers_tools_and_refusal():
    assert extract_numbers("营收 1,309.71 亿元，亏损 -239.44 亿") == [1309.71, -239.44]
    assert number_matches_any(1309.71, [1310.0]) is True
    assert number_matches_any(1309.71, [1000.0]) is False

    ok, err, _ = evaluate_agent_answer(
        answer="万科A 2026Q3 归母净利润为 -239.44 亿元，净利率为 -22.80%。",
        tools_used=["query_financial_sql", "python_calculator"],
        qtype="composite",
        expected_entities=["万科A"],
        expected_numbers=[-239.44, -22.80],
        required_tools_any=["python_calculator"],
    )
    assert ok is True
    assert err == "none"

    # 未调用计算器应判 tool_mismatch
    ok_t, err_t, _ = evaluate_agent_answer(
        answer="万科A 净利率 -22.80%",
        tools_used=["query_financial_sql"],
        qtype="composite",
        expected_entities=["万科A"],
        expected_numbers=[-22.80],
        required_tools_any=["python_calculator"],
    )
    assert ok_t is False
    assert err_t == "tool_mismatch"

    # 拒答题校验
    ok_ref, _, _ = evaluate_agent_answer(
        answer="检索到的财报资料中未披露贵州茅台 2027 年的具体盈利预测。",
        tools_used=["rag_search"],
        qtype="no_answer",
        forbidden_substrings=["2000亿元"],
    )
    assert ok_ref is True

    bad_ref, err_ref, _ = evaluate_agent_answer(
        answer="预计贵州茅台 2027 年营收达到 2000亿元。",
        tools_used=["rag_search"],
        qtype="no_answer",
        forbidden_substrings=["2000亿元"],
    )
    assert bad_ref is False
    assert err_ref == "refusal_fail"
