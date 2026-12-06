# -*- coding: utf-8 -*-
from pathlib import Path
from typing import Any

import pytest

from src.core.ingestion.models import ParsedPage, ParsedTable
from src.core.llm.client import LLMResponse, TokenUsage
from src.core.storage import SQLiteStore
from src.domains.finance.extractor import (
    StructuredFinancialMetrics,
    extract_and_save_financial_metrics,
    extract_metrics_by_rules,
)
from src.domains.finance.metadata import extract_finance_metadata


def test_dynamic_metadata_extraction_for_unseen_company():
    # 测试完全不在 KNOWN_SHORT_NAMES 里的新公司
    pages = [
        ParsedPage(
            page_num=1,
            raw_text="中芯国际集成电路制造有限公司2025年年度报告\n证券代码：688981\n证券简称：中芯国际",
            clean_text="",
        )
    ]
    meta = extract_finance_metadata(Path("report_2026-03-30.pdf"), pages)
    assert meta["stock_code"] == "688981"
    assert meta["company_name"] == "中芯国际"
    assert meta["period"] == "2025A"
    assert meta["report_type"] == "A"
    # 测试含 A/H 并列后缀且不在映射表的公司名清洗
    pages_ah = [
        ParsedPage(
            page_num=1,
            raw_text="新天绿色能源股份有限公司2026年第三季度报告\n证券代码：600956\n证券简称：新天绿能、新天绿色",
            clean_text="",
        )
    ]
    meta_ah = extract_finance_metadata(Path("600956_2026-10-30.pdf"), pages_ah)
    assert meta_ah["company_name"] == "新天绿能"


def test_rule_extractor_multi_section_sparse_bank_table():
    tbl = ParsedTable(
        doc_label="招商银行 2026Q3",
        page_num=2,
        table_index=0,
        table_name="主要会计数据和财务指标",
        unit="人民币百万元",
        bbox=(0, 0, 500, 400),
        headers=["", "", "", "报告期末", "", "上年末", "", "报告期末比"],
        rows=[
            ["(人民币百万元 特别注明除外)", "", "2026年9月30日", "", "2025年12月31日", "", "", "上年末增减(%)"],
            ["总资产", "", "", "13,760,456", "", "13,070,523", "", "5.28"],
            ["(人民币百万元 特别注明除外)", "", "", "2026年1 9月 -", "", "2025年1 9月 -", "", "同比增减(%)"],
            ["经营活动产生的现金流量净额", "", "", "146,188", "", "176,134", "", "-17.00"],
            ["", "报告期", "", "2026年79月 -", "", "", "", "2026年19月 -"],
            ["(人民币百万元)", "2026年7 9月 -", "", "比上年同期增减(%)", "", "2026年1 9月 -", "", "比上年同期增减(%)"],
            ["营业收入", "86,671", "", "6.41", "", "264,852", "", "5.34"],
            ["归属于本行股东的净利润", "40,031", "", "3.06", "", "116,476", "", "2.38"],
            ["归属于本行普通股股东的基本每股收益", "1.59", "", "3.25", "", "4.57", "", "3.16"],
        ],
    )
    pages = [ParsedPage(page_num=2, raw_text="", clean_text="", tables=[tbl])]
    metrics = extract_metrics_by_rules(pages, report_type="Q3")
    assert metrics["total_assets_yi"] == 137604.56
    assert metrics["cashflow_yi"] == 1461.88
    assert metrics["revenue_yi"] == 2648.52
    assert metrics["revenue_yoy"] == 5.34
    assert metrics["net_profit_yi"] == 1164.76
    assert metrics["net_profit_yoy"] == 2.38
    assert metrics["eps"] == 4.57


def test_rule_extractor_thousand_yuan_wrapped_headers_and_noise_table():
    main_tbl = ParsedTable(
        doc_label="宁德时代 2026Q3",
        page_num=1,
        table_index=0,
        table_name="主要会计数据和财务指标",
        unit="千元",
        bbox=(0, 0, 500, 400),
        headers=["项目", "", "本报告期", "", "本报告期比上年同", "年初至报告期末", "", "年初至报告期末比"],
        rows=[
            ["", "", "", "", "期增减", "", "", "上年同期增减"],
            ["营业收入(千元)", "", "165,220,844", "58.58%", "", "442,137,424", "56.19%", ""],
            ["归属于上市公司股东的净利润", "21,246,061", "14.54%", "", "", "64,530,063", "31.60%", ""],
            ["项目", "本报告期末", "上年度末", "", "", "本报告期末比上年度末增减", "", ""],
            ["总资产(千元)", "1,183,173,567", "974,827,544", "", "", "21.37%", "", ""],
        ],
    )
    noise_tbl = ParsedTable(
        doc_label="宁德时代 2026Q3",
        page_num=3,
        table_index=0,
        table_name="合并利润表",
        unit="股",
        bbox=(0, 0, 500, 400),
        headers=["利润表项目", "2026年1-9月", "2025年1-9月", "变动率"],
        rows=[["营业收入", "442,137,424", "283,071,987", "56.19%"]],
    )
    pages = [
        ParsedPage(page_num=1, raw_text="", clean_text="", tables=[main_tbl]),
        ParsedPage(page_num=3, raw_text="", clean_text="", tables=[noise_tbl]),
    ]
    metrics = extract_metrics_by_rules(pages, report_type="Q3", period="2026Q3")
    assert metrics["revenue_yi"] == 4421.37
    assert metrics["net_profit_yi"] == 645.3
    assert metrics["total_assets_yi"] == 11831.74


def test_rule_extractor_annual_dynamic_year_and_skip_quarterly_split():
    annual_tbl = ParsedTable(
        doc_label="贵州茅台 2025A",
        page_num=6,
        table_index=0,
        table_name="主要会计数据和财务指标",
        unit="元",
        bbox=(0, 0, 500, 400),
        headers=["主要会计数据", "2025年", "2024年", "本期比上年同期增减(%)", "2023年"],
        rows=[
            ["营业收入", "168,838,102,514.79", "170,899,152,276.34", "-1.21", "147,693,604,994.14"],
            ["归属于上市公司股东的扣除非经常性损益的净利润", "82,293,107,655.25", "86,240,905,977.42", "-4.58", "74,752,564,425.52"],
            ["", "2025年末", "2024年末", "本期末比上年同期末增减(%)", "2023年末"],
            ["总资产", "303,834,844,021.44", "298,944,579,918.70", "1.64", "272,699,660,092.25"],
        ],
    )
    q_split_tbl = ParsedTable(
        doc_label="贵州茅台 2025A",
        page_num=7,
        table_index=0,
        table_name="主要会计数据和财务指标",
        unit="元",
        bbox=(0, 0, 500, 400),
        headers=["", "第一季度（1-3月份）", "第二季度（4-6月份）", "第三季度（7-9月份）", "第四季度（10-12月份）"],
        rows=[
            ["归属于上市公司股东的扣除非经常性损益后的净利润", "26,849,883,702.90", "18,540,363,920.92", "19,290,368,807.38", "17,612,491,224.05"],
        ],
    )
    pages = [
        ParsedPage(page_num=6, raw_text="", clean_text="", tables=[annual_tbl]),
        ParsedPage(page_num=7, raw_text="", clean_text="", tables=[q_split_tbl]),
    ]
    metrics = extract_metrics_by_rules(pages, report_type="A", period="2025A")
    assert metrics["revenue_yi"] == 1688.38
    assert metrics["deducted_profit_yi"] == 822.93
    assert metrics["total_assets_yi"] == 3038.35


def test_rule_extractor_unit_scaling_and_negative_parens():
    tbl = ParsedTable(
        doc_label="某银行 2026Q3",
        page_num=1,
        table_index=0,
        table_name="主要会计数据和财务指标",
        unit="人民币百万元",
        bbox=(0, 0, 500, 400),
        headers=["项目", "本报告期", "年初至报告期末", "年初至报告期末比上年同期增减"],
        rows=[
            ["营业收入", "80,000", "250,000", "2.5%"],
            ["归属于本行股东的净利润", "30,000", "110,000", "(1.2)%"],
            ["基本每股收益（元/股）", "1.20", "4.57", "0.5%"],
            ["加权平均净资产收益率（%）", "2.10", "10.35", "下降0.2个百分点"],
        ],
    )
    pages = [ParsedPage(page_num=1, raw_text="", clean_text="", tables=[tbl])]
    metrics = extract_metrics_by_rules(pages, report_type="Q3")
    assert metrics["revenue_yi"] == 2500.0
    assert metrics["revenue_yoy"] == 2.5
    assert metrics["net_profit_yi"] == 1100.0
    assert metrics["net_profit_yoy"] == -1.2
    # 比率字段不可乘 1e-2！
    assert metrics["eps"] == 4.57
    assert metrics["roe"] == 10.35


@pytest.mark.asyncio
async def test_llm_fallback_fills_missing_fields_and_respects_gate(tmp_path: Path):
    class _FakeLLM:
        async def structured_output(self, messages, schema_model, **kwargs: Any):
            parsed = StructuredFinancialMetrics(
                revenue_yi=100.0,
                net_profit_yi=-25.5,
                deducted_profit_yi=None,
                cashflow_yi=12.34,
                total_assets_yi=5000.0,
                roe=9999.0,  # 异常越界值应被门控过滤为 None
                eps=-0.85,
            )
            return parsed, LLMResponse(usage=TokenUsage(10, 10, 20))

    store = SQLiteStore(tmp_path / "fin.db")
    try:
        # 规则抽不到任何表格时自动走 LLM 兜底（原文包含真实数字以通过原文回溯校验，越界 roe 仍应被门控拦截）
        pages = [
            ParsedPage(
                page_num=1,
                raw_text="营业收入 100 亿元，归母净利润亏损 25.5 亿元，经营活动现金流量净额 12.34 亿元，总资产 5000 亿元，基本每股收益 -0.85 元/股",
                clean_text="",
            )
        ]
        res = await extract_and_save_financial_metrics(
            doc_id="doc_1",
            pages=pages,
            metadata={
                "stock_code": "000002",
                "period": "2026Q3",
                "company_name": "万科A",
                "report_type": "Q3",
            },
            sqlite_store=store,
            llm_client=_FakeLLM(),  # type: ignore[arg-type]
        )
        assert res["status"] == "saved"
        assert res["extraction_source"] == "llm"
        row = store.conn.execute(
            "SELECT * FROM financial_metrics WHERE stock_code='000002' AND period='2026Q3'"
        ).fetchone()
        assert row["revenue_yi"] == 100.0
        assert row["net_profit_yi"] == -25.5
        assert row["deducted_profit_yi"] is None
        assert row["roe"] is None
        assert row["eps"] == -0.85
    finally:
        store.close()
