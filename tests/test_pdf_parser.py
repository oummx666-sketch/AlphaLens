# -*- coding: utf-8 -*-
from src.core.ingestion.models import ParsedTable, TableRuleSet
from src.core.ingestion.pdf_parser import (
    _alternate_decimal_candidates,
    can_inherit_header,
    safe_fix_number,
    verify_number_cell_against_corpus,
)


def test_safe_fix_number_variants():
    assert safe_fix_number("（2.0069）") == "-2.0069"
    assert safe_fix_number("123,456.78") == "123,456.78"
    assert safe_fix_number("130970743649 , , . 04") == "130,970,743,649.04"
    assert safe_fix_number("10499899845220,,,.") == "104,998,998,452.20"
    assert safe_fix_number("-2394392805747),,,.") == "-23,943,928,057.47"
    assert safe_fix_number("245.") == "2.45"
    assert safe_fix_number("001.%") == "0.01%"
    assert safe_fix_number("13760456,,") == "13,760,456"
    assert safe_fix_number("12345(1)") == "12345"
    assert safe_fix_number("不适用") == "不适用"
    assert safe_fix_number("１２．３４％") == "12.34%"


def test_alternate_decimal_recovers_four_digit_eps():
    raw = "-20069)."
    fixed = safe_fix_number(raw)
    assert fixed == "-200.69"
    # 假设页面正文是 '(2.0069)'，用语料核对会否决 -200.69 并由候选恢复为 -2.0069
    norm_corpus = "(2.0069)"
    _, _, cleared = verify_number_cell_against_corpus(fixed, norm_corpus)
    assert cleared is True
    recovered = None
    for cand in _alternate_decimal_candidates(raw):
        val, _, c_cleared = verify_number_cell_against_corpus(cand, norm_corpus)
        if not c_cleared and val:
            recovered = val
            break
    assert recovered == "-2.0069"


def test_table_to_markdown_chunks_splits_by_row_with_header():
    tbl = ParsedTable(
        doc_label="测试公司 2026Q3",
        page_num=3,
        table_index=0,
        table_name="主要会计数据",
        unit="百万元",
        bbox=(10.0, 20.0, 400.0, 300.0),
        headers=["项目", "本报告期", "年初至报告期末"],
        rows=[[f"指标{i}_" + "x" * 40, str(100 + i), str(200 + i)] for i in range(10)],
    )
    chunks = tbl.to_markdown_chunks(max_chars=260)
    assert len(chunks) >= 2
    for ch in chunks:
        assert "[测试公司 2026Q3 | 第3页 | 表名：主要会计数据 | 单位：百万元]" in ch
        assert "| 项目 | 本报告期 | 年初至报告期末 |" in ch


def test_can_inherit_header_guards():
    rules = TableRuleSet()
    prev = ParsedTable(
        doc_label="doc",
        page_num=2,
        table_index=0,
        table_name="股东表",
        unit="股",
        bbox=(10.0, 100.0, 500.0, 700.0),
        headers=["股东名称", "持股数量", "持股比例"],
        rows=[["张三", "1000", "1.0%"]],
    )
    # 满足条件：下一页顶部第0张表、列数匹配、无新标题
    assert can_inherit_header(
        prev,
        curr_page_num=3,
        curr_table_index_on_page=0,
        curr_bbox=(10.0, 50.0, 500.0, 300.0),
        page_height=800.0,
        above_text="",
        curr_rows=[["李四", "500", "0.5%"]],
        rules=rules,
    )
    # 遇到新章节标题应拦截
    assert not can_inherit_header(
        prev,
        curr_page_num=3,
        curr_table_index_on_page=0,
        curr_bbox=(10.0, 50.0, 500.0, 300.0),
        page_height=800.0,
        above_text="二、合并财务报表",
        curr_rows=[["李四", "500", "0.5%"]],
        rules=rules,
    )
    # 页面下半部分出现的新表不应继承
    assert not can_inherit_header(
        prev,
        curr_page_num=3,
        curr_table_index_on_page=0,
        curr_bbox=(10.0, 400.0, 500.0, 600.0),
        page_height=800.0,
        above_text="",
        curr_rows=[["李四", "500", "0.5%"]],
        rules=rules,
    )
