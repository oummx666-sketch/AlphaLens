# -*- coding: utf-8 -*-
"""AlphaLens CLI 入口（支持增量入库、状态统计与检索烟雾测试）。"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Dict, List, Optional

from src.core.config import ensure_utf8_stdout, get_settings
from src.core.embeddings import create_embedder
from src.core.ingestion import IngestionPipeline, extract_pdf_pages
from src.core.llm import LLMClient
from src.core.retrieval import BM25Index, QdrantVectorStore
from src.core.storage import SQLiteStore
from src.domains.base import DomainPlugin, GeneralPlugin
from src.domains.finance import FinancePlugin


def _build_plugin(domain: str) -> DomainPlugin:
    if domain == "finance":
        return FinancePlugin()
    if domain == "general":
        return GeneralPlugin()
    raise ValueError(f"未知领域插件: {domain}")


def _collect_pdfs(target: Path, limit: Optional[int]) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.rglob("*.pdf") if p.is_file())
        return files[:limit] if limit and limit > 0 else files
    raise FileNotFoundError(f"路径不存在: {target}")


async def _cmd_ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    plugin = _build_plugin(args.domain)
    sqlite_store = SQLiteStore(settings.sqlite_path)
    vector_store = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name=settings.qdrant_collection,
        vector_dim=settings.embedding_dim,
    )
    embedder = create_embedder(settings)
    llm_client = (
        LLMClient(
            api_key=settings.deepseek_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        if settings.deepseek_api_key and not args.skip_structured
        else None
    )

    pipeline = IngestionPipeline(
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        embedder=embedder,
        plugin=plugin,
        llm_client=llm_client,
    )

    pdfs = _collect_pdfs(Path(args.path), args.limit)
    print(f"[AlphaLens] 待处理 PDF: {len(pdfs)} 份 | 插件: {plugin.name} | Embedder: {embedder.model_name}", flush=True)

    counts: Dict[str, int] = {"indexed": 0, "updated": 0, "skipped": 0}
    try:
        for idx, pdf in enumerate(pdfs, 1):
            res = await pipeline.ingest_pdf(
                pdf, force=args.force, skip_structured=args.skip_structured
            )
            counts[res.status] = counts.get(res.status, 0) + 1
            extra = ""
            if res.plugin_result and res.plugin_result.get("status") == "saved":
                m = res.plugin_result["metrics"]
                extra = (
                    f" | {res.plugin_result['stock_code']} {res.plugin_result['period']}"
                    f" ({res.plugin_result['extraction_source']})"
                    f" 营收={m.get('revenue_yi')}亿 净利={m.get('net_profit_yi')}亿"
                )
            print(
                f"  [{idx}/{len(pdfs)}] {res.status.upper():<7} {res.file_name} "
                f"| 页={res.total_pages} 块={res.total_chunks} ({res.elapsed_ms:.0f}ms){extra}",
                flush=True,
            )
        print(f"[汇总] 新增={counts['indexed']} 更新={counts['updated']} 哈希跳过={counts['skipped']}", flush=True)
    finally:
        if llm_client is not None:
            await llm_client.close()
        vector_store.close()
        sqlite_store.close()


def _cmd_stats(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    sqlite_store = SQLiteStore(settings.sqlite_path)
    vector_store = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name=settings.qdrant_collection,
        vector_dim=settings.embedding_dim,
    )
    try:
        st = sqlite_store.get_stats()
        q_count = vector_store.count()
        print("===== AlphaLens 存储统计 =====")
        print(f"文档总数      : {st['documents']}")
        print(f"分块总数      : {st['total_chunks']} | 分布: {st['chunks_by_type']}")
        print(f"可检索块数    : {st['searchable_chunks']} (Qdrant 点数: {q_count})")

        has_fm = sqlite_store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='financial_metrics'"
        ).fetchone()
        if has_fm:
            rows = sqlite_store.conn.execute(
                """
                SELECT stock_code, period, company_name, revenue_yi, net_profit_yi,
                       deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps, extraction_source
                FROM financial_metrics
                ORDER BY stock_code, period
                """
            ).fetchall()
            print(f"\n===== 多期财务指标表 ({len(rows)} 条) =====")
            for r in rows:
                print(
                    f"  {r['stock_code']} {r['period']:<6} {r['company_name']:<6} "
                    f"| 营收={r['revenue_yi']}亿 净利={r['net_profit_yi']}亿 "
                    f"扣非={r['deducted_profit_yi']}亿 现金流={r['cashflow_yi']}亿 "
                    f"总资产={r['total_assets_yi']}亿 ROE={r['roe']}% EPS={r['eps']} "
                    f"[{r['extraction_source']}]"
                )
    finally:
        vector_store.close()
        sqlite_store.close()


def _cmd_search(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    plugin = _build_plugin(args.domain)
    sqlite_store = SQLiteStore(settings.sqlite_path)
    vector_store = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name=settings.qdrant_collection,
        vector_dim=settings.embedding_dim,
    )
    embedder = create_embedder(settings)
    try:
        filters: Dict[str, object] = {}
        if args.company:
            filters["stock_code"] = args.company
        if args.period:
            filters["period"] = args.period

        q_vec = embedder.embed_query(args.query)
        v_hits = vector_store.search(q_vec, top_k=args.top_k, filters=filters or None)

        bm25 = BM25Index(user_dict_paths=plugin.get_user_dict_paths())
        bm25.build(sqlite_store.get_searchable_chunks())
        b_hits = bm25.search(args.query, top_k=args.top_k, filters=filters or None)

        print(f"===== Qdrant Dense Top-{args.top_k} ({args.query}) =====")
        for i, h in enumerate(v_hits, 1):
            chunk = sqlite_store.get_chunk_by_id(h.chunk_id)
            preview = (chunk["text"] if chunk else "").replace("\n", " ")[:120]
            print(f"  [{i}] score={h.score:.4f} {h.payload.get('doc_label')} p.{h.payload.get('page_num')} | {preview}")

        print(f"\n===== BM25 Sparse Top-{args.top_k} ({args.query}) =====")
        for i, h in enumerate(b_hits, 1):
            m = h.chunk.get("metadata", {})
            preview = h.chunk["text"].replace("\n", " ")[:120]
            print(f"  [{i}] score={h.score:.4f} {m.get('doc_label')} p.{h.chunk.get('page_num')} | {preview}")
    finally:
        vector_store.close()
        sqlite_store.close()


async def _cmd_refresh_metrics(args: argparse.Namespace) -> None:
    """只重跑 PDF 前 10 页与多期财务指标抽取，不触碰 Qdrant 向量，2 秒完成指标规则刷新。"""
    settings = get_settings()
    settings.ensure_dirs()
    plugin = FinancePlugin()
    sqlite_store = SQLiteStore(settings.sqlite_path)
    llm_client = (
        LLMClient(
            api_key=settings.deepseek_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        if settings.deepseek_api_key and not args.skip_structured
        else None
    )
    pdfs = _collect_pdfs(Path(args.path), args.limit)
    print(f"[AlphaLens] 刷新财务指标: {len(pdfs)} 份 PDF", flush=True)
    try:
        for idx, pdf in enumerate(pdfs, 1):
            pages = extract_pdf_pages(
                pdf, doc_label=pdf.stem, table_rules=plugin.get_table_rules()
            )
            meta = plugin.extract_doc_metadata(pdf, pages)
            existing = sqlite_store.get_document_by_source(str(pdf.resolve()))
            doc_id = existing["doc_id"] if existing else pdf.stem
            res = await plugin.on_document_ingested(
                doc_id=doc_id,
                pdf_path=pdf,
                pages=pages,
                metadata=meta,
                sqlite_store=sqlite_store,
                llm_client=llm_client,
                skip_structured=args.skip_structured,
            )
            if res.get("status") == "saved":
                m = res["metrics"]
                print(
                    f"  [{idx}/{len(pdfs)}] {res['stock_code']} {res['period']} {res['company_name']}"
                    f" ({res['extraction_source']}) | 营收={m.get('revenue_yi')}亿"
                    f" 净利={m.get('net_profit_yi')}亿 扣非={m.get('deducted_profit_yi')}亿"
                    f" 总资产={m.get('total_assets_yi')}亿",
                    flush=True,
                )
    finally:
        if llm_client is not None:
            await llm_client.close()
        sqlite_store.close()


def main() -> None:
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="AlphaLens CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="增量入库单个 PDF 或目录")
    p_ing.add_argument("path", help="PDF 文件或目录路径")
    p_ing.add_argument("--domain", default="finance", choices=["finance", "general"])
    p_ing.add_argument("--limit", type=int, default=None, help="最多处理 N 份 PDF")
    p_ing.add_argument("--force", action="store_true", help="忽略哈希缓存强制重入库")
    p_ing.add_argument("--skip-structured", action="store_true", help="跳过 LLM 结构化兜底")

    p_ref = sub.add_parser("refresh-metrics", help="仅刷新多期财务指标表（不重算向量）")
    p_ref.add_argument("path", help="PDF 文件或目录路径")
    p_ref.add_argument("--limit", type=int, default=None)
    p_ref.add_argument("--skip-structured", action="store_true")

    sub.add_parser("stats", help="查看文档、分块、Qdrant 与财务表统计")

    p_sea = sub.add_parser("search", help="验证 Qdrant + BM25 双路检索")
    p_sea.add_argument("query", help="查询文本")
    p_sea.add_argument("--domain", default="finance", choices=["finance", "general"])
    p_sea.add_argument("--company", default=None, help="按 stock_code 过滤")
    p_sea.add_argument("--period", default=None, help="按报告期过滤，如 2026Q3")
    p_sea.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    if args.command == "ingest":
        asyncio.run(_cmd_ingest(args))
    elif args.command == "refresh-metrics":
        asyncio.run(_cmd_refresh_metrics(args))
    elif args.command == "stats":
        _cmd_stats(args)
    elif args.command == "search":
        _cmd_search(args)


if __name__ == "__main__":
    main()
