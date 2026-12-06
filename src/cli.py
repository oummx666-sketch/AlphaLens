# -*- coding: utf-8 -*-
"""AlphaLens CLI 入口（支持增量入库、状态统计与检索烟雾测试）。"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Dict, List, Optional

from src.core.agent import (
    AgentEngine,
    ConversationMemory,
    ToolRegistry,
    build_core_tools,
)
from src.core.config import ensure_utf8_stdout, get_settings
from src.core.domain import DomainPlugin
from src.core.embeddings import create_embedder
from src.core.ingestion import IngestionPipeline, extract_pdf_pages
from src.core.llm import LLMClient
from src.core.retrieval import (
    APIReranker,
    BM25Index,
    HybridRetriever,
    QdrantVectorStore,
)
from src.core.storage import SQLiteStore
from src.domains.finance import FinancePlugin
from src.domains.finance.fetcher import fetch_cninfo_reports
from src.domains.papers.fetcher import fetch_arxiv_papers
from src.domains.registry import create_plugin, list_plugin_names
from src.eval import (
    evaluate_extraction_against_gold,
    load_predicted_metrics_from_db,
    render_eval_markdown,
    render_extraction_eval_markdown,
    run_agent_benchmark,
    run_retrieval_ablation,
)


def _build_plugin(domain: str) -> DomainPlugin:
    return create_plugin(domain)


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
                if "metrics" in res.plugin_result:
                    m = res.plugin_result["metrics"]
                    extra = (
                        f" | {res.plugin_result['stock_code']} {res.plugin_result['period']}"
                        f" ({res.plugin_result['extraction_source']})"
                        f" 营收={m.get('revenue_yi')}亿 净利={m.get('net_profit_yi')}亿"
                    )
                elif "doc_type" in res.plugin_result:
                    extra = (
                        f" | [{res.plugin_result.get('doc_type')}]"
                        f" 表={res.plugin_result.get('table_count', 0)}"
                        f" {str(res.plugin_result.get('title') or '')[:48]}"
                    )
                elif "title" in res.plugin_result:
                    extra = (
                        f" | {res.plugin_result.get('year') or '-'} {res.plugin_result.get('venue') or '-'}"
                        f" arXiv:{res.plugin_result.get('arxiv_id') or '-'}"
                        f" ({res.plugin_result.get('extraction_source')})"
                        f" 指标={res.plugin_result.get('verified_metrics_count', 0)}"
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

        has_ap = sqlite_store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='academic_papers'"
        ).fetchone()
        if has_ap:
            p_rows = sqlite_store.conn.execute(
                """
                SELECT arxiv_id, year, venue, title, extraction_source
                FROM academic_papers
                ORDER BY year DESC NULLS LAST, title ASC
                """
            ).fetchall()
            print(f"\n===== 学术论文结构化表 ({len(p_rows)} 篇) =====")
            for r in p_rows:
                print(
                    f"  {r['year'] or '-':<4} {r['venue'] or '-':<8} "
                    f"arXiv:{r['arxiv_id'] or '-':<11} | {(r['title'] or '')[:64]} "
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
        if plugin.name != "general":
            filters["domain"] = plugin.name
        if args.company:
            filters["stock_code"] = args.company
        if args.period:
            filters["period"] = args.period
        if getattr(args, "arxiv_id", None):
            filters["arxiv_id"] = args.arxiv_id
        if getattr(args, "year", None) is not None:
            filters["year"] = args.year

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
    if getattr(args, "from_db", False) or not args.path:
        pdfs = [
            Path(d["source_path"])
            for d in sqlite_store.list_documents()
            if Path(d["source_path"]).exists()
        ]
        if args.limit and args.limit > 0:
            pdfs = pdfs[: args.limit]
    else:
        pdfs = _collect_pdfs(Path(args.path), args.limit)
    print(f"[AlphaLens] 刷新财务指标: {len(pdfs)} 份 PDF (max_pages={args.max_pages})", flush=True)
    try:
        for idx, pdf in enumerate(pdfs, 1):
            pages = extract_pdf_pages(
                pdf,
                doc_label=pdf.stem,
                table_rules=plugin.get_table_rules(),
                max_table_pages=args.max_pages,
                isolate_crash=True,
            )
            meta = plugin.extract_doc_metadata(pdf, pages)
            existing = sqlite_store.get_document_by_source(
                str(pdf.resolve()), domain="finance"
            )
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


def _build_agent_runtime(domain: str, mode: Optional[str] = None):
    settings = get_settings()
    settings.ensure_dirs()
    effective_mode = (
        mode
        if mode is not None
        else ("hybrid_rerank" if settings.use_rerank_default else "hybrid")
    )
    plugin = _build_plugin(domain)
    sqlite_store = SQLiteStore(settings.sqlite_path)
    vector_store = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name=settings.qdrant_collection,
        vector_dim=settings.embedding_dim,
    )
    embedder = create_embedder(settings)
    bm25 = BM25Index(user_dict_paths=plugin.get_user_dict_paths())
    reranker = (
        APIReranker(
            api_key=settings.siliconflow_api_key,
            api_url=settings.rerank_api_url,
            model=settings.rerank_model,
        )
        if settings.siliconflow_api_key
        else None
    )
    retriever = HybridRetriever(
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25,
        reranker=reranker,
        rrf_k=settings.rrf_k,
    )
    retriever.refresh_bm25()

    llm_client = LLMClient(
        api_key=settings.deepseek_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    registry = ToolRegistry()
    registry.register_many(
        build_core_tools(
            sqlite_store=sqlite_store,
            hybrid_retriever=retriever,
            default_mode=effective_mode,  # type: ignore[arg-type]
            plugin=plugin,
        )
    )
    registry.register_many(plugin.get_tools(sqlite_store, retriever))

    memory = ConversationMemory(
        sqlite_store=sqlite_store, window_turns=settings.memory_window_turns
    )
    agent = AgentEngine(
        llm_client=llm_client,
        tool_registry=registry,
        memory=memory,
        sqlite_store=sqlite_store,
        system_prompt_addon=plugin.get_system_prompt_addon(),
        max_steps=settings.agent_max_steps,
        enable_query_rewrite=settings.enable_query_rewrite,
    )
    return agent, llm_client, vector_store, sqlite_store


async def _run_single_ask(
    agent: AgentEngine, question: str, session_id: Optional[str], domain: str
) -> str:
    final_sid = session_id or ""
    print(f"\n[问题] {question}", flush=True)
    async for ev in agent.run_stream(question, session_id=session_id, domain=domain):
        etype = ev.get("event")
        if etype == "trace_start":
            final_sid = ev["session_id"]
            print(f"[Trace] {ev['trace_id']} | Session: {final_sid}", flush=True)
        elif etype == "query_rewritten":
            print(f"[Query改写] {ev['rewritten']}", flush=True)
        elif etype == "tool_start":
            print(
                f"  -> Step {ev['step']} 调用工具 `{ev['tool_name']}` 参数={ev['arguments']}",
                flush=True,
            )
        elif etype == "tool_end":
            status = "OK" if ev["ok"] else "ERR"
            print(
                f"  <- Step {ev['step']} `{ev['tool_name']}` [{status}] ({ev['latency_ms']:.0f}ms)",
                flush=True,
            )
        elif etype == "done":
            res = ev["result"]
            print("\n" + "=" * 68, flush=True)
            print(res["answer"], flush=True)
            print("=" * 68, flush=True)
            if res["sources"]:
                print(f"[引用来源 ({len(res['sources'])} 条)]", flush=True)
                for idx, s in enumerate(res["sources"][:8], 1):
                    print(
                        f"  [{idx}] {s['source']} 第{s['page']}页 ({s['chunk_type']}, score={s['score']})",
                        flush=True,
                    )
            u = res["usage"]
            print(
                f"[统计] 工具步数={len(res['tool_steps'])} | TTFT={res.get('ttft_ms', 0):.0f}ms | "
                f"总耗时={res['latency_ms']:.0f}ms | "
                f"Tokens={u['total_tokens']} (in={u['prompt_tokens']}, out={u['completion_tokens']})",
                flush=True,
            )
            g = res.get("grounding") or {}
            if g.get("total_numbers", 0) > 0:
                print(
                    f"[数字核验] 总业务数值={g['total_numbers']} | 有依据={g['grounded_numbers']} | "
                    f"无依据率={g['unsupported_rate'] * 100:.1f}% | 存疑={g.get('unsupported_numbers', [])}",
                    flush=True,
                )
    return final_sid


async def _cmd_ask(args: argparse.Namespace) -> None:
    agent, llm_client, vector_store, sqlite_store = _build_agent_runtime(
        args.domain, args.mode
    )
    try:
        await _run_single_ask(agent, args.question, args.session, args.domain)
    finally:
        await llm_client.close()
        vector_store.close()
        sqlite_store.close()


async def _cmd_chat(args: argparse.Namespace) -> None:
    agent, llm_client, vector_store, sqlite_store = _build_agent_runtime(
        args.domain, args.mode
    )
    sid = args.session
    print("[AlphaLens 多轮交互模式] 输入问题开始对话，输入 exit/quit 退出。", flush=True)
    try:
        while True:
            try:
                q = input("\n你> ").strip()
            except EOFError:
                break
            if not q or q.lower() in ("exit", "quit", "q"):
                break
            sid = await _run_single_ask(agent, q, sid, args.domain)
    finally:
        await llm_client.close()
        vector_store.close()
        sqlite_store.close()


async def _cmd_eval(args: argparse.Namespace) -> None:
    import json

    from src.api.deps import AppContainer

    container = AppContainer()
    try:
        stats = container.sqlite_store.get_stats()
        stats["qdrant_points"] = container.vector_store.count()
        ablation_unfiltered = None
        ablation_filtered = None
        agent_blind = None

        if args.retrieval_file:
            r_cases = json.loads(Path(args.retrieval_file).read_text(encoding="utf-8"))
            modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
            print(
                f"[Eval] 运行全库无过滤检索消融 ({len(r_cases)} 题, modes={modes})...",
                flush=True,
            )
            ablation_unfiltered = run_retrieval_ablation(
                container,
                r_cases,
                modes=modes,  # type: ignore[arg-type]
                top_k=args.top_k,
                use_metadata_filter=False,
                cold_start=True,
                measure_warm_cache=args.measure_warm_cache,
            )
            print("[Eval] 运行带 Metadata 过滤检索消融...", flush=True)
            ablation_filtered = run_retrieval_ablation(
                container,
                r_cases,
                modes=modes,  # type: ignore[arg-type]
                top_k=args.top_k,
                use_metadata_filter=True,
                cold_start=True,
                measure_warm_cache=False,
            )

        if args.agent_file:
            a_cases = json.loads(Path(args.agent_file).read_text(encoding="utf-8"))
            print(
                f"[Eval] 运行端到端 Agent 盲测评测 ({len(a_cases)} 题, split={args.split}, repeats={args.repeats})...",
                flush=True,
            )
            agent_blind = await run_agent_benchmark(
                container,
                a_cases,
                split=args.split,
                domain="finance",
                mode="hybrid",
                repeats=args.repeats,
            )

        md = render_eval_markdown(
            stats=stats,
            ablation_unfiltered=ablation_unfiltered,
            ablation_filtered=ablation_filtered,
            agent_blind=agent_blind,
        )
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")

        out_json = out_md.with_suffix(".json")
        out_json.write_text(
            json.dumps(
                {
                    "stats": stats,
                    "ablation_unfiltered": ablation_unfiltered,
                    "ablation_filtered": ablation_filtered,
                    "agent_blind": agent_blind,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[Eval] 报告已写入: {out_md}", flush=True)
        print(md, flush=True)
    finally:
        await container.close()


def _cmd_fetch(args: argparse.Namespace) -> None:
    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    rtypes = [r.strip().upper() for r in args.types.split(",") if r.strip()]
    results = fetch_cninfo_reports(
        codes, years=years, report_types=rtypes, output_dir=args.output
    )
    for r in results:
        print(
            f"  {r.stock_code} {r.year}{r.report_type:<2} -> {r.status.upper():<10} {r.file_path or r.message}",
            flush=True,
        )


def _cmd_fetch_papers(args: argparse.Namespace) -> None:
    ids = [x.strip() for x in (args.ids or "").split(",") if x.strip()]
    results = fetch_arxiv_papers(
        arxiv_ids=ids or None,
        query=args.query,
        max_results=args.max_results,
        output_dir=args.output,
    )
    for r in results:
        print(
            f"  arXiv:{r.arxiv_id:<11} -> {r.status.upper():<10} {r.file_path or r.message} | {r.title[:60]}",
            flush=True,
        )


def _cmd_delete(args: argparse.Namespace) -> None:
    """按 doc_id 级联删除文档（领域业务表 -> Qdrant 向量点 -> SQLite 文档与分块）。"""
    settings = get_settings()
    settings.ensure_dirs()
    sqlite_store = SQLiteStore(settings.sqlite_path)
    vector_store = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name=settings.qdrant_collection,
        vector_dim=settings.embedding_dim,
    )
    try:
        doc = sqlite_store.get_document_by_id(args.doc_id)
        if not doc:
            print(f"[错误] 未找到文档: {args.doc_id}", flush=True)
            raise SystemExit(1)
        dom = str(doc.get("domain") or "general")
        try:
            plugin = _build_plugin(dom)
            plugin.on_document_deleted(args.doc_id, sqlite_store)
        except Exception:
            pass
        vector_store.delete_by_doc_id(args.doc_id)
        sqlite_store.delete_document(args.doc_id)
        st = sqlite_store.get_stats()
        print(
            f"[已删除] {args.doc_id} ({dom} | {doc['file_name']}) | "
            f"剩余文档={st['documents']} SQLite可检索块={st['searchable_chunks']} Qdrant点数={vector_store.count()}",
            flush=True,
        )
    finally:
        vector_store.close()
        sqlite_store.close()


def _cmd_doctor(args: argparse.Namespace) -> None:
    """SQLite 与 Qdrant 一致性对账诊断；带 --fix 时自动补齐缺失或漂移的向量点。"""
    settings = get_settings()
    settings.ensure_dirs()
    sqlite_store = SQLiteStore(settings.sqlite_path)
    vector_store = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name=settings.qdrant_collection,
        vector_dim=settings.embedding_dim,
    )
    embedder = None
    try:
        docs = sqlite_store.list_documents()
        indexed_doc_ids = {d["doc_id"] for d in docs if d["status"] == "indexed"}
        known_doc_ids = {d["doc_id"] for d in docs}
        st = sqlite_store.get_stats()
        q_total = vector_store.count()
        q_doc_ids = vector_store.list_doc_ids()
        orphan_doc_ids = sorted(q_doc_ids - known_doc_ids)

        print("===== AlphaLens 数据一致性对账 (SQLite vs Qdrant) =====", flush=True)
        print(
            f"文档总数={len(docs)} (已索引={len(indexed_doc_ids)}) | SQLite 可检索块={st['searchable_chunks']} | "
            f"Qdrant 点数={q_total} | 差值={st['searchable_chunks'] - q_total} | Qdrant孤儿文档={len(orphan_doc_ids)}",
            flush=True,
        )

        mismatches = []
        for d in docs:
            doc_id = d["doc_id"]
            sql_chunks = sqlite_store.get_searchable_chunks_by_doc(doc_id, only_indexed=False)
            q_cnt = vector_store.count_by_doc_id(doc_id)
            if len(sql_chunks) != q_cnt or d["status"] != "indexed":
                mismatches.append((d, sql_chunks, q_cnt))
                print(
                    f"  [异常] {d['file_name']} (status={d['status']}) | "
                    f"SQLite={len(sql_chunks)} vs Qdrant={q_cnt}",
                    flush=True,
                )

        for oid in orphan_doc_ids:
            ocnt = vector_store.count_by_doc_id(oid)
            print(
                f"  [孤儿向量] doc_id={oid} 不存在于 SQLite documents，Qdrant 残留 {ocnt} 个点",
                flush=True,
            )

        if not mismatches and not orphan_doc_ids and st["searchable_chunks"] == q_total:
            print("[OK] 所有文档的 SQLite 可检索块与 Qdrant 向量点完全一致。", flush=True)
            return

        if not args.fix:
            print(
                f"[提示] 发现 {len(mismatches)} 份异常文档、{len(orphan_doc_ids)} 个 Qdrant 孤儿文档，可追加 `--fix` 自动修复。",
                flush=True,
            )
            return

        for oid in orphan_doc_ids:
            vector_store.delete_by_doc_id(oid)
            print(f"  [已清理孤儿向量] doc_id={oid}", flush=True)

        embedder = create_embedder(settings) if any(len(sc) > 0 for _, sc, _ in mismatches) else None
        for d, sql_chunks, _ in mismatches:
            doc_id = d["doc_id"]
            if not sql_chunks:
                # 严禁将 0 分块的 failed/indexing 空文档洗白为 indexed，仅清理其可能残留的 Qdrant 向量
                vector_store.delete_by_doc_id(doc_id)
                print(
                    f"  [跳过空文档] {d['file_name']} (status={d['status']}, SQLite=0 块)，已清理残留向量，请重新执行 ingest",
                    flush=True,
                )
                continue
            print(
                f"  [修复中] {d['file_name']} ({len(sql_chunks)} 个可检索块)...",
                flush=True,
            )
            vector_store.delete_by_doc_id(doc_id)
            assert embedder is not None
            vectors = embedder.embed_texts([c["text"] for c in sql_chunks])
            payloads = []
            for c in sql_chunks:
                pl = dict(c.get("metadata", {}))
                pl.update(
                    {
                        "doc_id": c["doc_id"],
                        "parent_id": c.get("parent_id"),
                        "chunk_type": c["chunk_type"],
                        "page_num": c["page_num"],
                        "file_name": d["file_name"],
                    }
                )
                payloads.append(pl)
            vector_store.upsert_points(
                [c["chunk_id"] for c in sql_chunks], vectors, payloads
            )
            new_q = vector_store.count_by_doc_id(doc_id)
            if new_q == len(sql_chunks):
                sqlite_store.update_document_status(doc_id, "indexed")
                print(
                    f"  [已修复] {d['file_name']} -> SQLite={len(sql_chunks)}, Qdrant={new_q}",
                    flush=True,
                )
            else:
                print(
                    f"  [修复失败] {d['file_name']} -> SQLite={len(sql_chunks)}, Qdrant={new_q}",
                    flush=True,
                )
        print(
            f"[对账完成] 最终 SQLite={sqlite_store.get_stats()['searchable_chunks']} | "
            f"Qdrant={vector_store.count()}",
            flush=True,
        )
    finally:
        vector_store.close()
        sqlite_store.close()


def _cmd_eval_extraction(args: argparse.Namespace) -> None:
    import json

    settings = get_settings()
    settings.ensure_dirs()
    gold_path = Path(args.gold_file)
    if not gold_path.exists():
        raise FileNotFoundError(f"金标文件不存在: {gold_path}")

    gold_records = json.loads(gold_path.read_text(encoding="utf-8"))
    baseline_report = None
    if args.baseline_json:
        baseline_report = json.loads(
            Path(args.baseline_json).read_text(encoding="utf-8")
        )

    sqlite_store = SQLiteStore(settings.sqlite_path)
    try:
        predicted = load_predicted_metrics_from_db(sqlite_store)
    finally:
        sqlite_store.close()

    report = evaluate_extraction_against_gold(gold_records, predicted)
    md = render_extraction_eval_markdown(report, baseline_report=baseline_report)

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    out_json = Path(args.output_json) if args.output_json else out_md.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Eval-Extraction] 报告已写入: {out_md} / {out_json}", flush=True)
    print(md, flush=True)


def main() -> None:
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="AlphaLens CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    plugin_choices = list_plugin_names()

    p_ing = sub.add_parser("ingest", help="增量入库单个 PDF 或目录")
    p_ing.add_argument("path", help="PDF 文件或目录路径")
    p_ing.add_argument("--domain", default="finance", choices=plugin_choices)
    p_ing.add_argument("--limit", type=int, default=None, help="最多处理 N 份 PDF")
    p_ing.add_argument("--force", action="store_true", help="忽略哈希缓存强制重入库")
    p_ing.add_argument("--skip-structured", action="store_true", help="跳过 LLM 结构化兜底")

    p_ref = sub.add_parser("refresh-metrics", help="仅刷新多期财务指标表（不重算向量）")
    p_ref.add_argument("path", nargs="?", default=None, help="PDF 文件或目录路径（可省略并配 --from-db）")
    p_ref.add_argument("--from-db", action="store_true", help="直接从 SQLite 已入库文档列表刷新")
    p_ref.add_argument("--max-pages", type=int, default=35, help="最多扫描并精细抽表的页数（默认 35）")
    p_ref.add_argument("--limit", type=int, default=None)
    p_ref.add_argument("--skip-structured", action="store_true")

    sub.add_parser("stats", help="查看文档、分块、Qdrant 与财务表统计")

    p_del = sub.add_parser("delete", help="按 doc_id 级联删除文档、领域表记录与 Qdrant 向量")
    p_del.add_argument("doc_id", help="要删除的文档 doc_id")

    p_doc = sub.add_parser("doctor", help="核对 SQLite 与 Qdrant 数据一致性并支持自动修复")
    p_doc.add_argument("--fix", action="store_true", help="自动为不一致文档重新补写缺失向量点")

    p_sea = sub.add_parser("search", help="验证 Qdrant + BM25 双路检索")
    p_sea.add_argument("query", help="查询文本")
    p_sea.add_argument("--domain", default="finance", choices=plugin_choices)
    p_sea.add_argument("--company", default=None, help="按 stock_code 过滤")
    p_sea.add_argument("--period", default=None, help="按报告期过滤，如 2026Q3")
    p_sea.add_argument("--arxiv-id", default=None, help="按 arXiv 编号过滤，如 1706.03762")
    p_sea.add_argument("--year", type=int, default=None, help="按论文发表年份过滤，如 2023")
    p_sea.add_argument("--top-k", type=int, default=5)

    p_ask = sub.add_parser("ask", help="使用多步 Function Calling Agent 执行问答")
    p_ask.add_argument("question", help="提问内容")
    p_ask.add_argument("--session", default=None, help="指定 session_id 延续多轮对话")
    p_ask.add_argument("--domain", default="finance", choices=plugin_choices)
    p_ask.add_argument(
        "--mode",
        default=None,
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
    )

    p_chat = sub.add_parser("chat", help="进入终端多轮对话模式")
    p_chat.add_argument("--session", default=None, help="可选既有 session_id")
    p_chat.add_argument("--domain", default="finance", choices=plugin_choices)
    p_chat.add_argument(
        "--mode",
        default=None,
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
    )

    p_srv = sub.add_parser("serve", help="启动 FastAPI 异步后端与 Web 前端")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    p_fetch = sub.add_parser("fetch", help="通过巨潮接口批量下载多期财报 PDF")
    p_fetch.add_argument("--codes", required=True, help="逗号分隔 6 位股票代码，如 600519,000858")
    p_fetch.add_argument("--years", default="2025,2026", help="逗号分隔年份")
    p_fetch.add_argument("--types", default="A,Q3", help="逗号分隔报告类型 A,Q3,H1,Q1")
    p_fetch.add_argument("--output", default="data/fetched_pdfs")

    p_fp = sub.add_parser("fetch-papers", help="通过公开 arXiv API 批量下载学术论文 PDF")
    p_fp.add_argument("--ids", default=None, help="逗号分隔 arXiv ID，如 1706.03762,2005.11401")
    p_fp.add_argument("--query", default=None, help="按关键词检索 arXiv（与 --ids 二选一）")
    p_fp.add_argument("--max-results", type=int, default=8, help="关键词检索最大篇数（默认 8）")
    p_fp.add_argument("--output", default="data/papers", help="PDF 保存目录")

    p_eval = sub.add_parser("eval", help="运行无泄露检索四模式消融与 Agent 盲测评测")
    p_eval.add_argument("--retrieval-file", default=None, help="检索消融题库 JSON")
    p_eval.add_argument("--agent-file", default=None, help="端到端盲测题库 JSON")
    p_eval.add_argument("--split", default="blind_test")
    p_eval.add_argument("--modes", default="bm25,dense,hybrid,hybrid_rerank")
    p_eval.add_argument("--top-k", type=int, default=5)
    p_eval.add_argument(
        "--measure-warm-cache",
        action="store_true",
        help="额外复测热缓存命中延迟，输出冷/热对照表",
    )
    p_eval.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="端到端盲测重复运行轮次（>1 时自动计算一致率与通过率标准差）",
    )
    p_eval.add_argument("--output-md", default="eval_reports/m53_eval_report.md")

    p_ex = sub.add_parser("eval-extraction", help="按独立金标评测 financial_metrics 字段级准确率")
    p_ex.add_argument("--gold-file", required=True, help="独立金标 JSON 路径")
    p_ex.add_argument("--baseline-json", default=None, help="可选基线评测 JSON（用于 Before vs After 对比）")
    p_ex.add_argument("--output-md", default="eval_reports/m52_extraction_eval.md")
    p_ex.add_argument("--output-json", default=None)

    args = parser.parse_args()
    if args.command == "ingest":
        asyncio.run(_cmd_ingest(args))
    elif args.command == "refresh-metrics":
        asyncio.run(_cmd_refresh_metrics(args))
    elif args.command == "stats":
        _cmd_stats(args)
    elif args.command == "delete":
        _cmd_delete(args)
    elif args.command == "doctor":
        _cmd_doctor(args)
    elif args.command == "search":
        _cmd_search(args)
    elif args.command == "ask":
        asyncio.run(_cmd_ask(args))
    elif args.command == "chat":
        asyncio.run(_cmd_chat(args))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("src.api.server:app", host=args.host, port=args.port, reload=False)
    elif args.command == "fetch":
        _cmd_fetch(args)
    elif args.command == "fetch-papers":
        _cmd_fetch_papers(args)
    elif args.command == "eval":
        asyncio.run(_cmd_eval(args))
    elif args.command == "eval-extraction":
        _cmd_eval_extraction(args)


if __name__ == "__main__":
    main()
