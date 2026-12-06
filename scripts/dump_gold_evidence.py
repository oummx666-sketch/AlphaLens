# -*- coding: utf-8 -*-
"""本机金标核验辅助脚本：导出每份已入库 PDF 前 35 页的核心财务指标页原文与表格，供人工核验制作金标。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import ensure_utf8_stdout, get_settings
from src.core.ingestion import extract_pdf_pages
from src.core.storage import SQLiteStore
from src.domains.finance import FinancePlugin
from src.domains.finance.extractor import select_core_financial_pages
from src.eval.extraction_eval import EVAL_FIELDS


def main() -> None:
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="导出已入库财报核心页原文供核验制作金标")
    parser.add_argument("--max-pages", type=int, default=35)
    parser.add_argument("--output-txt", default="storage/gold_review_dump.txt")
    parser.add_argument("--template-json", default="storage/gold_template_blank.json")
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_dirs()
    plugin = FinancePlugin()
    store = SQLiteStore(settings.sqlite_path)
    try:
        docs = store.list_documents()
    finally:
        store.close()

    dump_lines: List[str] = []
    template_items: List[Dict[str, Any]] = []

    print(f"[Dump] 发现已入库文档 {len(docs)} 份，开始扫描前 {args.max_pages} 页核心表...", flush=True)
    for idx, doc in enumerate(docs, 1):
        pdf_path = Path(doc["source_path"])
        if not pdf_path.exists():
            print(f"  [跳过] 文件不存在: {pdf_path}", flush=True)
            continue
        meta = doc.get("metadata") or {}
        stock_code = str(meta.get("stock_code") or "")
        period = str(meta.get("period") or "")
        company_name = str(meta.get("company_name") or pdf_path.stem)

        pages = extract_pdf_pages(
            pdf_path,
            doc_label=pdf_path.stem,
            table_rules=plugin.get_table_rules(),
            max_table_pages=args.max_pages,
            isolate_crash=True,
        )
        core_pages = select_core_financial_pages(pages, max_scan_pages=args.max_pages, top_n=4)
        first_page = core_pages[0].page_num if core_pages else 1

        dump_lines.append("=" * 80)
        dump_lines.append(
            f"[{idx}/{len(docs)}] {stock_code} | {period} | {company_name} | {pdf_path.name} "
            f"| 命中核心页: {[p.page_num for p in core_pages]}"
        )
        dump_lines.append("=" * 80)
        for p in core_pages:
            dump_lines.append(f"\n--- 第 {p.page_num} 页 ---")
            for t in p.tables:
                for chunk in t.to_markdown_chunks(max_chars=2400):
                    dump_lines.append(chunk)
            if p.raw_text:
                dump_lines.append("[原文片段]")
                dump_lines.append(p.raw_text[:2500])
        dump_lines.append("\n")

        template_items.append(
            {
                "stock_code": stock_code,
                "period": period,
                "company_name": company_name,
                "file_name": pdf_path.name,
                "source_page": first_page,
                "metrics": {f: None for f in EVAL_FIELDS},
            }
        )
        print(f"  [{idx}/{len(docs)}] 完成 {stock_code} {period} {company_name} (核心页 {[p.page_num for p in core_pages]})", flush=True)

    out_txt = Path(args.output_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(dump_lines), encoding="utf-8")

    out_tpl = Path(args.template_json)
    out_tpl.parent.mkdir(parents=True, exist_ok=True)
    out_tpl.write_text(json.dumps(template_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 原文核验单已输出至: {out_txt}\n[完成] 空白金标模板已输出至: {out_tpl}", flush=True)


if __name__ == "__main__":
    main()
