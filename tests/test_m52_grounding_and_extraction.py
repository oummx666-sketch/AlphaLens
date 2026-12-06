# -*- coding: utf-8 -*-
"""M5.2 专项验收测试：繁简累计列、多级表头与跨字段勾稽、LLM原文回溯、答案级数字核验与金标评测。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.core.agent import (
    AgentEngine,
    ConversationMemory,
    ToolRegistry,
    ToolSpec,
    verify_answer_grounding,
)
from src.core.ingestion.models import ParsedPage, ParsedTable
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.storage import SQLiteStore
from src.domains.finance.extractor import (
    extract_metrics_with_evidence,
    validate_financial_metrics,
    verify_metric_in_corpus,
)
from src.eval.extraction_eval import (
    evaluate_extraction_against_gold,
    render_extraction_eval_markdown,
)


def test_traditional_hkex_q3_cumulative_vs_single_quarter_extraction():
    """复现繁体港交所三季报（7至9月 vs 1至9月，百万元单位），确保取累计值而非单季值。"""
    tbl = ParsedTable(
        doc_label="工商银行_2026Q3",
        table_name="主要會計數據和財務指標",
        page_num=2,
        table_index=0,
        bbox=(0, 0, 500, 400),
        unit="人民幣百萬元",
        headers=[
            "項目",
            "2026年 7至9月",
            "比上年 7至9月 增減(%)",
            "2026年 1至9月",
            "比上年 1至9月 增減(%)",
        ],
        rows=[
            ["營業收入", "220,974", "1.20", "667,137", "2.35"],
            ["歸屬於母公司股東的淨利潤", "111,958", "0.85", "285,640", "1.12"],
            ["經營活動產生的現金流量淨額", "不適用", "不適用", "1,544,650", "8.40"],
            ["基本每股收益（元/股）", "0.30", "0.00", "0.78", "1.30"],
            ["加權平均權益回報率（%）", "3.10", "-0.12", "9.33", "-0.25"],
        ],
    )
    page = ParsedPage(page_num=2, raw_text="主要會計數據 單位：人民幣百萬元", clean_text="", tables=[tbl])
    metrics, source_pages, raw_evidence, flags = extract_metrics_with_evidence(
        [page], report_type="Q3", period="2026Q3"
    )
    assert metrics["revenue_yi"] == pytest.approx(6671.37, abs=0.01)
    assert metrics["net_profit_yi"] == pytest.approx(2856.40, abs=0.01)
    assert metrics["cashflow_yi"] == pytest.approx(15446.50, abs=0.01)
    assert metrics["eps"] == pytest.approx(0.78, abs=0.001)
    assert metrics["roe"] == pytest.approx(9.33, abs=0.01)
    assert source_pages["revenue_yi"] == 2
    assert raw_evidence["revenue_yi"]["raw"] == "667,137"
    assert not flags


def test_multilevel_header_and_eps_sign_mismatch_guard():
    """复现多级「调整前/调整后」表头与 EPS 异号勾稽拦截。"""
    tbl = ParsedTable(
        doc_label="中信证券_2026Q3",
        table_name="主要会计数据和财务指标",
        page_num=3,
        table_index=0,
        bbox=(0, 0, 500, 400),
        unit="元",
        headers=[
            "项目",
            "本报告期",
            "上年同期",
            "",
            "本报告期比上年同期增减幅度(%)",
            "年初至报告期末",
            "上年同期",
            "",
            "年初至报告期末比上年同期增减幅度(%)",
        ],
        rows=[
            ["", "", "调整前", "调整后", "", "", "调整前", "调整后", ""],
            ["营业收入", "20000000000", "18000000000", "18100000000", "10.50", "55000000000", "50000000000", "50200000000", "9.56"],
            ["归属于母公司股东的净利润", "11000000000", "9000000000", "9100000000", "20.88", "31022000000", "28000000000", "28100000000", "10.40"],
            ["基本每股收益（元/股）", "0.72", "0.60", "0.61", "18.03", "2.05", "1.85", "1.86", "10.22"],
        ],
    )
    page = ParsedPage(page_num=3, raw_text="主要会计数据和财务指标", clean_text="", tables=[tbl])
    metrics, _, _, _ = extract_metrics_with_evidence([page], report_type="Q3", period="2026Q3")
    assert metrics["revenue_yi"] == pytest.approx(550.0, abs=0.01)
    assert metrics["net_profit_yi"] == pytest.approx(310.22, abs=0.01)
    assert metrics["eps"] == pytest.approx(2.05, abs=0.01)

    cleaned, flags = validate_financial_metrics(
        {"net_profit_yi": 310.22, "eps": -25.0, "roe": -8.5},
        report_type="Q3",
    )
    assert cleaned["eps"] is None
    assert cleaned["roe"] is None
    assert "eps_sign_mismatch_dropped" in flags
    assert "roe_sign_mismatch_dropped" in flags

    # 验证多指标粘连行（同一单元格混入营业收入+净利润）被规则安全跳过而非重复赋值
    merged_tbl = ParsedTable(
        doc_label="粘连表测试",
        table_name="主要会计数据",
        page_num=19,
        table_index=0,
        bbox=(0, 0, 500, 400),
        unit="元",
        headers=["项目", "2025年", "2024年"],
        rows=[
            ["营业收入\n归属于母公司股东的净利润", "74,854,368,352.85", "58,119,003,450.22"],
        ],
    )
    merged_metrics, _, _, _ = extract_metrics_with_evidence(
        [ParsedPage(page_num=19, raw_text="", clean_text="", tables=[merged_tbl])],
        report_type="A",
        period="2025A",
    )
    assert merged_metrics["revenue_yi"] is None
    assert merged_metrics["net_profit_yi"] is None


def test_llm_corpus_grounding_blocks_hallucinated_numbers_and_allows_scaled():
    """验证 LLM 原文回溯校验拦截编造数字，同时放行百万元/元换算后的真实数值。"""
    corpus = "主要會計數據（單位：人民幣百萬元） 營業收入 667,137 歸屬於母公司股東的淨利潤 285,640"
    assert verify_metric_in_corpus("revenue_yi", 6671.37, corpus) == "667,137"
    assert verify_metric_in_corpus("total_assets_yi", 20800.0, corpus) is None

    cleaned, flags = validate_financial_metrics(
        {"revenue_yi": 6671.37, "total_assets_yi": 20800.0},
        report_type="A",
        corpus_text=corpus,
        enforce_corpus_grounding=True,
    )
    assert cleaned["revenue_yi"] == pytest.approx(6671.37, abs=0.01)
    assert cleaned["total_assets_yi"] is None
    assert "llm_ungrounded_dropped:total_assets_yi" in flags


def test_answer_grounding_checker_noise_scale_negative_and_hallucination():
    """验证领域无关答案级数字核验器的噪声过滤、单位换算、负数亏损与无依据抓捕。"""
    evidence = [
        '{"ok": true, "rows": [{"revenue": 130971000000, "net_profit_yi": -239.44, "margin": 76.52}]}'
    ]
    good_answer = (
        "1. 根据2026年三季报（第3页，代码600519），该公司营业收入为 1309.71亿元，"
        "归母净利润亏损 239.44亿元，净利率为 76.52%。"
    )
    rep_ok = verify_answer_grounding(good_answer, evidence)
    assert rep_ok.total_numbers == 3
    assert rep_ok.grounded_numbers == 3
    assert rep_ok.unsupported_numbers == []
    assert rep_ok.unsupported_rate == 0.0

    bad_answer = "根据资料，营业收入为 1309.71亿元，但预计研发费用高达 999.88亿元。"
    rep_bad = verify_answer_grounding(bad_answer, evidence)
    assert rep_bad.total_numbers == 2
    assert rep_bad.grounded_numbers == 1
    assert rep_bad.unsupported_numbers == ["999.88亿元"]
    assert rep_bad.unsupported_rate == 0.5


@pytest.mark.asyncio
async def test_agent_engine_persists_grounding_in_result_and_trace(tmp_path: Path):
    """验证 AgentEngine.run 端到端产出 result.grounding 并落盘至 SQLite traces.grounding_json。"""

    class _MockLLM:
        def __init__(self) -> None:
            self.step = 0

        async def chat_stream_with_tools(self, messages: List[Dict[str, Any]], **kwargs: Any):
            self.step += 1
            if self.step == 1:
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        tool_calls=[ToolCallRequest("tc_g1", "get_val", "{}")],
                        usage=TokenUsage(20, 10, 30),
                    ),
                }
            else:
                ans = "查询结果为 128.50亿元，另外编造一个 888.88亿元。"
                yield {"type": "content", "delta": ans}
                yield {
                    "type": "done",
                    "response": LLMResponse(content=ans, usage=TokenUsage(30, 15, 45)),
                }

    store = SQLiteStore(tmp_path / "grounding_trace.db")
    reg = ToolRegistry()

    async def _get_val(_args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "revenue_yi": 128.50}

    reg.register(ToolSpec("get_val", "get val", {"type": "object"}, _get_val))
    try:
        engine = AgentEngine(
            llm_client=_MockLLM(),  # type: ignore[arg-type]
            tool_registry=reg,
            memory=ConversationMemory(store),
            sqlite_store=store,
        )
        res = await engine.run("测试数字核验落盘", session_id="s_grd")
        assert res.grounding["total_numbers"] == 2
        assert res.grounding["grounded_numbers"] == 1
        assert res.grounding["unsupported_numbers"] == ["888.88亿元"]
        assert res.grounding["unsupported_rate"] == 0.5

        traces = store.list_traces()
        assert len(traces) == 1
        assert traces[0]["grounding"]["unsupported_numbers"] == ["888.88亿元"]
    finally:
        store.close()


def test_extraction_gold_evaluator_error_types_and_before_after_markdown():
    """验证金标评测器精准识别 6 类错误归因并正确渲染 Before vs After 对比报告。"""
    gold = [
        {
            "stock_code": "601398",
            "period": "2026Q3",
            "company_name": "工商银行",
            "metrics": {
                "revenue_yi": 6671.37,
                "net_profit_yi": 2856.40,
                "deducted_profit_yi": None,
                "cashflow_yi": 15446.50,
                "total_assets_yi": 578234.37,
                "roe": 9.33,
                "eps": 0.78,
            },
        },
        {
            "stock_code": "601012",
            "period": "2025A",
            "company_name": "隆基绿能",
            "metrics": {
                "revenue_yi": 825.00,
                "net_profit_yi": -86.00,
                "deducted_profit_yi": None,
                "cashflow_yi": None,
                "total_assets_yi": 1500.00,
                "roe": None,
                "eps": -1.14,
            },
        },
    ]

    pred_before = {
        ("601398", "2026Q3"): {
            "metrics": {
                "revenue_yi": 2209.74,
                "net_profit_yi": 285640.0,
                "deducted_profit_yi": 99.0,
                "cashflow_yi": None,
                "total_assets_yi": 578234.37,
                "roe": 9.33,
                "eps": -0.78,
            }
        }
    }

    rep_before = evaluate_extraction_against_gold(gold, pred_before)
    errs = rep_before["error_breakdown"]
    assert errs["missing_row"] == 1
    assert errs["missing_field"] == 1
    assert errs["false_positive"] == 1
    assert errs["sign_error"] == 1
    assert errs["scale_error"] == 1
    assert errs["value_mismatch"] == 1

    pred_after = {
        ("601398", "2026Q3"): {"metrics": gold[0]["metrics"]},
        ("601012", "2025A"): {"metrics": gold[1]["metrics"]},
    }
    rep_after = evaluate_extraction_against_gold(gold, pred_after)
    assert rep_after["field_accuracy_pct"] == 100.0
    assert rep_after["non_null_recall_pct"] == 100.0

    md = render_extraction_eval_markdown(rep_after, baseline_report=rep_before)
    assert "Before vs After" in md
    assert "已修复问题明细" in md
    assert "工商银行" in md
