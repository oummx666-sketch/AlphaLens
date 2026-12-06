# -*- coding: utf-8 -*-
"""财务指标抽取层独立金标评测与 Before/After 对比报告模块。"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.core.storage import SQLiteStore

EVAL_FIELDS: Tuple[str, ...] = (
    "revenue_yi",
    "net_profit_yi",
    "deducted_profit_yi",
    "cashflow_yi",
    "total_assets_yi",
    "roe",
    "eps",
)

_SCALE_POWERS = (1, 2, 3, 4, 5, 6, 8)


def _is_scale_error(pred: float, gold: float) -> bool:
    if pred == 0 or gold == 0:
        return False
    ratio = abs(pred / gold)
    inv_ratio = abs(gold / pred)
    for k in _SCALE_POWERS:
        factor = 10.0 ** k
        if abs(ratio - factor) / factor <= 0.05 or abs(inv_ratio - factor) / factor <= 0.05:
            return True
    return False


def _values_match(pred: float, gold: float, rel_tol: float, abs_tol: float) -> bool:
    return abs(pred - gold) <= max(abs_tol, abs(gold) * rel_tol)


def load_predicted_metrics_from_db(
    sqlite_store: SQLiteStore,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """从 SQLite financial_metrics 表加载全部预测记录，键为 (stock_code, period)。"""
    with sqlite_store.lock:
        has_table = sqlite_store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='financial_metrics'"
        ).fetchone()
        if not has_table:
            return {}
        rows = sqlite_store.conn.execute("SELECT * FROM financial_metrics").fetchall()

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        d = dict(r)
        key = (str(d["stock_code"]).strip(), str(d["period"]).strip())
        metrics = {f: d.get(f) for f in EVAL_FIELDS}
        out[key] = {
            "stock_code": key[0],
            "period": key[1],
            "company_name": d.get("company_name", ""),
            "extraction_source": d.get("extraction_source", ""),
            "metrics": metrics,
            "source_pages": json.loads(d.get("source_pages_json") or "{}")
            if "source_pages_json" in d
            else {},
            "audit_flags": json.loads(d.get("audit_flags_json") or "[]")
            if "audit_flags_json" in d
            else [],
        }
    return out


def evaluate_extraction_against_gold(
    gold_records: Sequence[Dict[str, Any]],
    predicted_records: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    rel_tol: float = 0.01,
    abs_tol: float = 0.02,
) -> Dict[str, Any]:
    """按独立金标计算字段级准确率、非空字段召回率、各字段细分指标与 6 类错误归因。"""
    total_fields = 0
    matched_fields = 0
    non_null_gold = 0
    non_null_recalled = 0
    matched_rows = 0

    by_field: Dict[str, Dict[str, int]] = {
        f: {"matched": 0, "total": 0, "non_null_gold": 0, "non_null_matched": 0}
        for f in EVAL_FIELDS
    }
    error_breakdown: Dict[str, int] = defaultdict(int)
    mismatches: List[Dict[str, Any]] = []

    for g in gold_records:
        stock_code = str(g["stock_code"]).strip()
        period = str(g["period"]).strip()
        company_name = str(g.get("company_name") or stock_code)
        g_metrics = g.get("metrics") or {}
        key = (stock_code, period)
        pred_row = predicted_records.get(key)

        if pred_row is None:
            error_breakdown["missing_row"] += 1
            for f in EVAL_FIELDS:
                g_val = g_metrics.get(f)
                total_fields += 1
                by_field[f]["total"] += 1
                if g_val is not None:
                    non_null_gold += 1
                    by_field[f]["non_null_gold"] += 1
            mismatches.append(
                {
                    "stock_code": stock_code,
                    "period": period,
                    "company_name": company_name,
                    "field": "*",
                    "gold": "ROW_EXISTS",
                    "predicted": None,
                    "error_type": "missing_row",
                }
            )
            continue

        matched_rows += 1
        p_metrics = pred_row.get("metrics") or pred_row

        for f in EVAL_FIELDS:
            g_val = g_metrics.get(f)
            p_val = p_metrics.get(f)
            total_fields += 1
            by_field[f]["total"] += 1

            if g_val is None and p_val is None:
                matched_fields += 1
                by_field[f]["matched"] += 1
                continue

            if g_val is None and p_val is not None:
                error_breakdown["false_positive"] += 1
                mismatches.append(
                    {
                        "stock_code": stock_code,
                        "period": period,
                        "company_name": company_name,
                        "field": f,
                        "gold": None,
                        "predicted": p_val,
                        "error_type": "false_positive",
                    }
                )
                continue

            non_null_gold += 1
            by_field[f]["non_null_gold"] += 1
            gf = float(g_val)

            if p_val is None:
                error_breakdown["missing_field"] += 1
                mismatches.append(
                    {
                        "stock_code": stock_code,
                        "period": period,
                        "company_name": company_name,
                        "field": f,
                        "gold": gf,
                        "predicted": None,
                        "error_type": "missing_field",
                    }
                )
                continue

            pf = float(p_val)
            if _values_match(pf, gf, rel_tol=rel_tol, abs_tol=abs_tol):
                matched_fields += 1
                non_null_recalled += 1
                by_field[f]["matched"] += 1
                by_field[f]["non_null_matched"] += 1
                continue

            if (pf * gf < 0) and (abs(gf) > abs_tol):
                err_type = "sign_error"
            elif _is_scale_error(pf, gf):
                err_type = "scale_error"
            else:
                err_type = "value_mismatch"

            error_breakdown[err_type] += 1
            mismatches.append(
                {
                    "stock_code": stock_code,
                    "period": period,
                    "company_name": company_name,
                    "field": f,
                    "gold": gf,
                    "predicted": pf,
                    "error_type": err_type,
                }
            )

    field_summary: Dict[str, Dict[str, Any]] = {}
    for f, st in by_field.items():
        field_summary[f] = {
            "matched": st["matched"],
            "total": st["total"],
            "accuracy_pct": round(st["matched"] * 100.0 / max(1, st["total"]), 2),
            "non_null_recall_pct": round(
                st["non_null_matched"] * 100.0 / max(1, st["non_null_gold"]), 2
            ),
        }

    return {
        "total_docs": len(gold_records),
        "covered_docs": matched_rows,
        "total_fields": total_fields,
        "matched_fields": matched_fields,
        "field_accuracy_pct": round(matched_fields * 100.0 / max(1, total_fields), 2),
        "non_null_gold_fields": non_null_gold,
        "non_null_recalled_fields": non_null_recalled,
        "non_null_recall_pct": round(non_null_recalled * 100.0 / max(1, non_null_gold), 2),
        "by_field": field_summary,
        "error_breakdown": dict(error_breakdown),
        "mismatches": mismatches,
    }


def render_extraction_eval_markdown(
    report: Dict[str, Any],
    *,
    baseline_report: Optional[Dict[str, Any]] = None,
) -> str:
    """渲染财报抽取金标评测报告；传入 baseline_report 时生成 Before vs After 对比表。"""
    lines: List[str] = [
        "# AlphaLens 财务指标抽取独立金标评测报告",
        "",
        "## 一、总体指标",
        "",
        f"- 金标文档数：**{report['total_docs']}** | 落表覆盖数：**{report['covered_docs']}**",
        f"- 字段级总准确率：**{report['matched_fields']} / {report['total_fields']} ({report['field_accuracy_pct']:.2f}%)**",
        f"- 非空字段召回准确率：**{report['non_null_recalled_fields']} / {report['non_null_gold_fields']} ({report['non_null_recall_pct']:.2f}%)**",
        f"- 错误归因分布：`{report['error_breakdown'] or '无'}`",
        "",
    ]

    if baseline_report is not None:
        d_acc = round(report["field_accuracy_pct"] - baseline_report["field_accuracy_pct"], 2)
        d_rec = round(report["non_null_recall_pct"] - baseline_report["non_null_recall_pct"], 2)
        d_cov = report["covered_docs"] - baseline_report["covered_docs"]
        lines.extend(
            [
                "## 二、Before vs After 修复对比",
                "",
                "| 指标 | Before (基线) | After (M5.2) | 变化 |",
                "|---|---:|---:|---:|",
                f"| 落表覆盖文档数 | {baseline_report['covered_docs']} / {baseline_report['total_docs']} | {report['covered_docs']} / {report['total_docs']} | {d_cov:+d} |",
                f"| 字段级总准确率 | {baseline_report['field_accuracy_pct']:.2f}% | {report['field_accuracy_pct']:.2f}% | {d_acc:+.2f}% |",
                f"| 非空字段召回准确率 | {baseline_report['non_null_recall_pct']:.2f}% | {report['non_null_recall_pct']:.2f}% | {d_rec:+.2f}% |",
                f"| 错误明细总数 | {len(baseline_report.get('mismatches', []))} | {len(report.get('mismatches', []))} | {len(report.get('mismatches', [])) - len(baseline_report.get('mismatches', [])):+d} |",
                "",
            ]
        )

        after_keys = {
            (m["stock_code"], m["period"], m["field"])
            for m in report.get("mismatches", [])
        }
        fixed = [
            m
            for m in baseline_report.get("mismatches", [])
            if (m["stock_code"], m["period"], m["field"]) not in after_keys
        ]
        if fixed:
            lines.extend(
                [
                    "### 已修复问题明细",
                    "",
                    "| 公司 | 报告期 | 字段 | 原错误类型 | 基线值 → 金标值 |",
                    "|---|---|---|---|---|",
                ]
            )
            for item in fixed:
                lines.append(
                    f"| {item['company_name']} ({item['stock_code']}) | {item['period']} | `{item['field']}` | `{item['error_type']}` | `{item['predicted']}` → `{item['gold']}` |"
                )
            lines.append("")

    lines.extend(
        [
            "## 三、各字段细分准确率",
            "",
            "| 字段 | 匹配 / 总数 | 字段准确率 | 非空召回率 |",
            "|---|---:|---:|---:|",
        ]
    )
    for f, info in report["by_field"].items():
        lines.append(
            f"| `{f}` | {info['matched']} / {info['total']} | {info['accuracy_pct']:.2f}% | {info['non_null_recall_pct']:.2f}% |"
        )
    lines.append("")

    if report.get("mismatches"):
        lines.extend(
            [
                "## 四、当前残余错误明细",
                "",
                "| 公司 | 报告期 | 字段 | 错误类型 | 金标值 | 预测值 |",
                "|---|---|---|---|---:|---:|",
            ]
        )
        for m in report["mismatches"]:
            lines.append(
                f"| {m['company_name']} ({m['stock_code']}) | {m['period']} | `{m['field']}` | `{m['error_type']}` | `{m['gold']}` | `{m['predicted']}` |"
            )
        lines.append("")

    return "\n".join(lines)
