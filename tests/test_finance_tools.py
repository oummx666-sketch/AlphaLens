# -*- coding: utf-8 -*-
from pathlib import Path

import pytest

from src.core.storage import SQLiteStore
from src.domains.finance.calc_tool import safe_calculate
from src.domains.finance.extractor import ensure_finance_schema
from src.domains.finance.sql_tool import check_sql_safety, execute_readonly_sql


def test_sql_safety_gate_blocks_malicious_queries():
    bad_cases = [
        "",
        "DELETE FROM financial_metrics",
        "DROP TABLE financial_metrics",
        "UPDATE financial_metrics SET revenue_yi = 0",
        "SELECT * FROM financial_metrics; DROP TABLE documents",
        "SELECT * FROM financial_metrics -- comment",
        "PRAGMA table_info(financial_metrics)",
        "INSERT INTO financial_metrics VALUES ('1','2')",
        "SELECT 1 + 1",
    ]
    for sql in bad_cases:
        ok, reason = check_sql_safety(sql)
        assert ok is False, f"应拦截 SQL: {sql}"
        assert reason

    ok, _ = check_sql_safety(
        "SELECT company_name, revenue_yi FROM financial_metrics WHERE period='2026Q3' ORDER BY revenue_yi DESC LIMIT 3;"
    )
    assert ok is True


def test_readonly_sql_execution_and_multi_period_query(tmp_path: Path):
    db_path = tmp_path / "sql_test.db"
    store = SQLiteStore(db_path)
    ensure_finance_schema(store)
    store.conn.executemany(
        """
        INSERT INTO financial_metrics (
            stock_code, period, company_name, report_type,
            revenue_yi, net_profit_yi, extraction_source, source_doc_id, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'rule', 'd1', '2026-12-05')
        """,
        [
            ("600519", "2025A", "贵州茅台", "A", 1688.38, 823.20),
            ("600519", "2026Q3", "贵州茅台", "Q3", 1309.71, 644.67),
            ("000002", "2026Q3", "万科A", "Q3", 1049.99, -239.44),
        ],
    )
    store.conn.commit()
    store.close()

    res = execute_readonly_sql(
        db_path,
        "SELECT company_name, period, revenue_yi, net_profit_yi FROM financial_metrics WHERE net_profit_yi < 0",
    )
    assert res["ok"] is True
    assert res["row_count"] == 1
    assert res["rows"][0]["company_name"] == "万科A"

    # 错误列名时返回 schema_hint 便于模型自我纠错
    bad = execute_readonly_sql(db_path, "SELECT no_such_col FROM financial_metrics")
    assert bad["ok"] is False
    assert "financial_metrics" in bad["schema_hint"]


def test_ast_safe_calculator_normal_and_injection_blocked():
    assert round(safe_calculate("(-239.44 / 1049.99) * 100"), 2) == -22.80
    assert round(safe_calculate("1688.38 - 1309.71"), 2) == 378.67
    assert safe_calculate("round(sum([10, 20, 30]) / 3, 2)") == 20.0
    assert safe_calculate("sqrt(16) + pow(2, 3)") == 12.0

    # 恶意注入全部拒绝
    for evil in [
        "__import__('os').system('echo hacked')",
        "(1).__class__.__base__",
        "open('secret.txt').read()",
        "2 ** 1000000",
        "10 / 0",
    ]:
        with pytest.raises((ValueError, ZeroDivisionError, SyntaxError)):
            safe_calculate(evil)
