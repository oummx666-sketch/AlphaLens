"""M8 财报抽取表头占位列对齐修复回归测试。"""

from __future__ import annotations

from src.core.ingestion.models import ParsedPage, ParsedTable
from src.domains.finance.extractor import (
    _build_aligned_header_labels,
    extract_metrics_with_evidence,
)


def test_build_aligned_header_labels_filters_placeholder_item_column() -> None:
    """多级/分段子表头中的占位词 '项目'/'項目' 不应混入 compact_headers 导致右移错列。"""
    header_rows = [
        ["", "项目", "本报告期末", "上年度末", "", "本报告期末比上年度末增减", "", ""],
    ]
    aligned, compact = _build_aligned_header_labels(header_rows)
    assert compact == ["本报告期末", "上年度末", "本报告期末比上年度末增减"]
    assert aligned[0] == ""
    assert aligned[1] == "本报告期末"


def test_extract_metrics_sub_header_with_shifted_item_placeholder() -> None:
    """当分段子表头第 1 列为 '项目' 而数据行第 1 列为空时，应准确提取本报告期末而非上年度末。"""
    table = ParsedTable(
        doc_label="test",
        page_num=1,
        table_index=0,
        bbox=(0.0, 0.0, 100.0, 100.0),
        table_name="主要会计数据和财务指标",
        unit="千元",
        headers=["项目", "", "本报告期", "", "本报告期比上年同期增减", "年初至报告期末"],
        rows=[
            ["营业收入(千元)", "", "100,000,000", "", "10.00%", "300,000,000"],
            ["", "项目", "本报告期末", "上年度末", "", "本报告期末比上年度末增减", "", ""],
            ["总资产(千元)", "", "1,183,173,567", "974,827,544", "", "21.37%", "", ""],
        ],
    )
    page = ParsedPage(page_num=1, raw_text="主要会计数据和财务指标", clean_text="主要会计数据和财务指标", tables=[table])

    cleaned, _, raw_ev, _ = extract_metrics_with_evidence(
        [page], report_type="Q3", period="2026Q3"
    )
    assert cleaned["total_assets_yi"] == 11831.74
    assert raw_ev["total_assets_yi"]["raw"] == "1,183,173,567"


def test_extract_metrics_normal_aligned_table_unaffected() -> None:
    """正常紧密对齐表格不受占位词过滤影响。"""
    table = ParsedTable(
        doc_label="test",
        page_num=1,
        table_index=0,
        bbox=(0.0, 0.0, 100.0, 100.0),
        table_name="主要会计数据和财务指标",
        unit="亿元",
        headers=["项目", "本报告期末", "上年度末", "本报告期末比上年度末增减"],
        rows=[
            ["总资产", "6087.92", "5500.00", "10.69%"],
        ],
    )
    page = ParsedPage(page_num=1, raw_text="主要会计数据和财务指标", clean_text="主要会计数据和财务指标", tables=[table])

    cleaned, _, _, _ = extract_metrics_with_evidence(
        [page], report_type="A", period="2025A"
    )
    assert cleaned["total_assets_yi"] == 6087.92
