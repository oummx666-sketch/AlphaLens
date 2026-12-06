# -*- coding: utf-8 -*-
"""M6 通用学术论文插件（papers）与多领域防串库强隔离全套自动化验收测试。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Sequence

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.api.server import create_app
from src.core.agent import build_core_tools
from src.core.config import Settings
from src.core.domain import GeneralPlugin
from src.core.embeddings.base import BaseEmbedder
from src.core.ingestion import IngestionPipeline
from src.core.ingestion.models import ParsedPage, ParsedTable
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.retrieval import BM25Index, HybridRetriever, QdrantVectorStore
from src.core.storage import SQLiteStore
from src.domains.finance import FinancePlugin
from src.domains.finance.extractor import ensure_finance_schema
from src.domains.papers import (
    PAPERS_TABLE_RULES,
    PapersPlugin,
    ensure_papers_schema,
    execute_papers_readonly_sql,
    extract_and_save_paper_record,
    extract_paper_metadata,
    fetch_arxiv_papers,
)
from src.domains.papers.extractor import (
    PaperMetricItem,
    StructuredPaperSummary,
    verify_key_metrics_against_pages,
)
from src.domains.registry import create_default_plugins, list_plugin_names


class _FixedEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "fixed-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.9, 0.1, 0.0, 0.0] for _ in texts]


def _make_pdf(path: Path, pages_text: Sequence[str]) -> Path:
    doc = pymupdf.open()
    for txt in pages_text:
        page = doc.new_page()
        rect = pymupdf.Rect(48, 56, page.rect.width - 48, page.rect.height - 56)
        page.insert_textbox(rect, txt, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def test_paper_metadata_and_table_rules():
    """验证通用论文元数据抽取（含 arXiv 竖排边注清理、年份、会议、DOI、作者）与实验表规则。"""
    p1_text = (
        "a\nr\nX\ni\nv\n:\n2\n3\n1\n0\n.\n1\n1\n5\n1\n1\n"
        "Published as a conference paper at ICLR 2024\n"
        "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection\n"
        "Akari Asai1, Zeqiu Wu1, Yizhong Wang1, Avirup Sil2, Hannaneh Hajishirzi1\n"
        "1University of Washington  2IBM Research AI\n"
        "arXiv:2310.11511v1  [cs.CL]  17 Oct 2023\n"
        "DOI: 10.48550/arXiv.2310.11511\n"
        "Abstract\n"
        "Large language models exhibit remarkable capabilities..."
    )
    pages = [ParsedPage(page_num=1, raw_text=p1_text, clean_text=p1_text)]
    meta = extract_paper_metadata(Path("2310.11511_Self_RAG.pdf"), pages)

    assert meta["arxiv_id"] == "2310.11511"
    assert meta["year"] == 2024
    assert meta["venue"] == "ICLR"
    assert meta["doi"] == "10.48550/arXiv.2310.11511"
    assert "Self-RAG" in meta["title"]
    assert "Akari Asai" in meta["authors"]
    assert "et al." in meta["authors"]
    assert "[2024]" in meta["doc_label"]
    assert "arXiv:2310.11511" in meta["doc_label"]

    # 实验表规则应覆盖主流学术表格类型与指标单位
    rule_names = [name for name, _ in PAPERS_TABLE_RULES.table_type_rules]
    assert any("Main Results" in n for n in rule_names)
    assert any("Ablation" in n for n in rule_names)
    assert PAPERS_TABLE_RULES.unit_fallback_re is not None
    assert PAPERS_TABLE_RULES.unit_fallback_re.search("BLEU-4 28.4, F1 81.2%, 12.5 ms")


def test_key_metrics_backtracking_verification_filters_hallucination():
    """验证关键实验数值原文回溯校验：真实指标保留、错页自动修正、原文无依据指标直接拦截。"""
    p1 = ParsedPage(
        page_num=1,
        raw_text="Abstract: Our model achieves 28.4 BLEU on WMT 2014 English-to-German.",
        clean_text="Abstract: Our model achieves 28.4 BLEU on WMT 2014 English-to-German.",
    )
    p5 = ParsedPage(
        page_num=5,
        raw_text="Table 2 Main Results",
        clean_text="Table 2 Main Results",
        tables=[
            ParsedTable(
                doc_label="Transformer",
                page_num=5,
                table_index=0,
                table_name="Main Results",
                unit="BLEU",
                bbox=(0, 0, 100, 100),
                headers=["Model", "EN-DE BLEU", "EN-FR BLEU"],
                rows=[["Transformer (big)", "28.4", "41.8"]],
            )
        ],
    )
    items = [
        PaperMetricItem(metric_name="EN-DE BLEU", dataset="WMT14 En-De", value="28.4 BLEU", source_page=1),
        PaperMetricItem(metric_name="EN-FR BLEU", dataset="WMT14 En-Fr", value="41.8 BLEU", source_page=2),  # 错页应自动纠为 p.5
        PaperMetricItem(metric_name="Hallucinated F1", dataset="FakeBench", value="99.7%", source_page=5),  # 原文不存在应拦截
    ]
    verified, flags = verify_key_metrics_against_pages(items, [p1, p5])
    assert len(verified) == 2
    assert verified[0]["source_page"] == 1 and verified[0]["verified"] is True
    assert verified[1]["source_page"] == 5 and verified[1]["verified"] is True
    assert any("metric_page_corrected:EN-FR BLEU:2->5" in f for f in flags)
    assert any("dropped_unverified_metric:Hallucinated F1=99.7%" in f for f in flags)


def test_papers_sql_four_layer_security(tmp_path: Path):
    """验证 query_papers_sql 四重安全防线：禁跨表（含 financial_metrics/messages/sqlite_master）、禁递归 CTE、超时熔断与合法查询放行。"""
    db_path = tmp_path / "papers_sec.db"
    store = SQLiteStore(db_path)
    ensure_finance_schema(store)
    ensure_papers_schema(store)
    store.ensure_session("s1", title="机密会话", domain="papers")
    store.append_message("s1", "user", "TOP_SECRET_TOKEN_XYZ")
    with store.lock:
        store.conn.execute(
            """
            INSERT INTO financial_metrics (
                stock_code, period, company_name, report_type,
                revenue_yi, extraction_source, source_doc_id, updated_at
            ) VALUES ('600519', '2025A', '贵州茅台', 'A', 1688.38, 'rule', 'f1', '2026-12-06')
            """
        )
        store.conn.execute(
            """
            INSERT INTO academic_papers (
                doc_id, title, authors, year, venue, arxiv_id, doi,
                research_problem, core_method, datasets_json, key_metrics_json,
                limitations, source_pages_json, audit_flags_json, extraction_source, updated_at
            ) VALUES (
                'p1', 'Attention Is All You Need', 'Ashish Vaswani et al.', 2017, 'NeurIPS', '1706.03762', '',
                '序列建模并行度受限于循环结构', '提出完全基于自注意力的 Transformer 架构',
                '["WMT 2014 En-De", "WMT 2014 En-Fr"]',
                '[{"metric_name": "BLEU", "value": "28.4", "source_page": 8}]',
                '长序列二次复杂度', '{"abstract": 1}', '[]', 'rule+llm', '2026-12-06'
            )
            """
        )
        store.conn.commit()
    store.close()

    # 1. 跨表越权（含 financial_metrics、messages、sessions、traces、documents、sqlite_master）全部拒绝
    for evil_sql in [
        "SELECT * FROM financial_metrics",
        "SELECT content FROM messages",
        "SELECT * FROM sessions",
        "SELECT * FROM traces",
        "SELECT * FROM documents",
        "SELECT name FROM sqlite_master WHERE type='table'",
        "SELECT * FROM academic_papers WHERE EXISTS (SELECT 1 FROM financial_metrics)",
        "DROP TABLE academic_papers",
        "SELECT * FROM academic_papers; SELECT * FROM messages",
    ]:
        res = execute_papers_readonly_sql(db_path, evil_sql)
        assert res["ok"] is False, f"应拦截越权 SQL: {evil_sql}"
        assert "TOP_SECRET_TOKEN_XYZ" not in json.dumps(res, ensure_ascii=False)
        assert "贵州茅台" not in json.dumps(res, ensure_ascii=False)

    # 2. 递归 CTE 死循环拦截
    rec = execute_papers_readonly_sql(
        db_path,
        "WITH RECURSIVE loop(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM loop) SELECT x FROM loop",
    )
    assert rec["ok"] is False

    # 3. 合法 SELECT + REPLACE() 放行
    ok_res = execute_papers_readonly_sql(
        db_path,
        "SELECT arxiv_id, REPLACE(venue, 'NeurIPS', 'NIPS') AS v, year FROM academic_papers",
    )
    assert ok_res["ok"] is True
    assert ok_res["rows"][0]["arxiv_id"] == "1706.03762"
    assert ok_res["rows"][0]["v"] == "NIPS"

    # 4. 笛卡尔积慢查询被 progress_handler 物理中断
    store2 = SQLiteStore(db_path)
    with store2.lock:
        store2.conn.executemany(
            """
            INSERT OR IGNORE INTO academic_papers (
                doc_id, title, authors, year, venue, arxiv_id, updated_at
            ) VALUES (?, ?, 'Author', 2024, 'arXiv', ?, '2026-12-06')
            """,
            [(f"px_{i}", f"Paper {i}", f"2401.{i:05d}") for i in range(120)],
        )
        store2.conn.commit()
    store2.close()

    slow = execute_papers_readonly_sql(
        db_path,
        "SELECT COUNT(*) FROM academic_papers a, academic_papers b, academic_papers c, academic_papers d",
        timeout_seconds=0.1,
    )
    assert slow["ok"] is False
    assert "超时" in slow["error"] or "interrupted" in slow["error"].lower()


@pytest.mark.asyncio
async def test_multi_domain_strict_isolation_with_filter_fallback(tmp_path: Path):
    """核心红线：finance 与 papers 同库共存，rag_search（含 filter_fallback 与伪造 domain 过滤）和 list_documents 严守零串库。"""
    store = SQLiteStore(tmp_path / "shared.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    embedder = _FixedEmbedder()
    try:
        # 写入 finance 文档（包含关键词 "transformer" / "营收" 用于故意诱导跨库召回）
        store.upsert_document(
            doc_id="fin_1",
            source_path="/fin/maotai_2025A.pdf",
            file_name="maotai_2025A.pdf",
            sha256="h_fin_1",
            domain="finance",
            total_pages=20,
            chunk_count=1,
            metadata={
                "domain": "finance",
                "stock_code": "600519",
                "company_name": "贵州茅台",
                "period": "2025A",
                "doc_label": "贵州茅台(600519) 2025A",
            },
            status="indexed",
        )
        fin_chunk = {
            "chunk_id": "fin_1:c0",
            "doc_id": "fin_1",
            "parent_id": None,
            "chunk_type": "child",
            "page_num": 2,
            "chunk_index": 0,
            "text": "贵州茅台 2025A 营业收入 1688.38 亿元，同时提及 transformer attention 数字化转型。",
            "metadata": {
                "domain": "finance",
                "stock_code": "600519",
                "period": "2025A",
                "doc_label": "贵州茅台(600519) 2025A",
            },
            "is_searchable": True,
        }

        # 写入 papers 文档（包含关键词 "营收" 用于故意诱导跨库召回）
        store.upsert_document(
            doc_id="pap_1",
            source_path="/papers/1706.03762.pdf",
            file_name="1706.03762.pdf",
            sha256="h_pap_1",
            domain="papers",
            total_pages=15,
            chunk_count=1,
            metadata={
                "domain": "papers",
                "title": "Attention Is All You Need",
                "arxiv_id": "1706.03762",
                "year": 2017,
                "venue": "NeurIPS",
                "doc_label": "[2017] Attention Is All You Need (arXiv:1706.03762)",
            },
            status="indexed",
        )
        store.upsert_document(
            doc_id="pap_2",
            source_path="/papers/2310.11511.pdf",
            file_name="2310.11511.pdf",
            sha256="h_pap_2",
            domain="papers",
            total_pages=22,
            chunk_count=1,
            metadata={
                "domain": "papers",
                "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                "arxiv_id": "2310.11511",
                "year": 2023,
                "venue": "ICLR",
                "doc_label": "[2023] Self-RAG: Learning to Retrieve, Generate, and Critique (arXiv:2310.11511)",
            },
            status="indexed",
        )
        pap_chunks = [
            {
                "chunk_id": "pap_1:c0",
                "doc_id": "pap_1",
                "parent_id": None,
                "chunk_type": "child",
                "page_num": 3,
                "chunk_index": 0,
                "text": "The Transformer model relies entirely on multi-head self-attention achieving 28.4 BLEU. 营收测试词",
                "metadata": {
                    "domain": "papers",
                    "arxiv_id": "1706.03762",
                    "year": 2017,
                    "doc_label": "[2017] Attention Is All You Need (arXiv:1706.03762)",
                },
                "is_searchable": True,
            },
            {
                "chunk_id": "pap_2:c0",
                "doc_id": "pap_2",
                "parent_id": None,
                "chunk_type": "child",
                "page_num": 4,
                "chunk_index": 0,
                "text": "Self-RAG introduces special reflection tokens ISREL, ISSUP, ISUSE to critique retrieved passages.",
                "metadata": {
                    "domain": "papers",
                    "arxiv_id": "2310.11511",
                    "year": 2023,
                    "doc_label": "[2023] Self-RAG: Learning to Retrieve, Generate, and Critique (arXiv:2310.11511)",
                },
                "is_searchable": True,
            },
        ]

        all_chunks = [fin_chunk] + pap_chunks
        store.insert_chunks(all_chunks)
        vstore.upsert_points(
            [c["chunk_id"] for c in all_chunks],
            embedder.embed_texts([c["text"] for c in all_chunks]),
            [dict(c["metadata"], doc_id=c["doc_id"]) for c in all_chunks],
        )

        bm25 = BM25Index()
        retriever = HybridRetriever(
            sqlite_store=store,
            vector_store=vstore,
            embedder=embedder,
            bm25_index=bm25,
        )
        retriever.refresh_bm25()

        papers_plugin = PapersPlugin()
        finance_plugin = FinancePlugin()
        general_plugin = GeneralPlugin()

        papers_tools = {
            t.name: t
            for t in build_core_tools(
                sqlite_store=store, hybrid_retriever=retriever, plugin=papers_plugin
            )
        }
        finance_tools = {
            t.name: t
            for t in build_core_tools(
                sqlite_store=store, hybrid_retriever=retriever, plugin=finance_plugin
            )
        }
        general_tools = {
            t.name: t
            for t in build_core_tools(
                sqlite_store=store, hybrid_retriever=retriever, plugin=general_plugin
            )
        }

        # 1. list_documents 严格按 domain 隔离
        p_list = await papers_tools["list_documents"].handler({})
        assert p_list["total"] == 2
        assert {d["doc_id"] for d in p_list["documents"]} == {"pap_1", "pap_2"}

        f_list = await finance_tools["list_documents"].handler({})
        assert f_list["total"] == 1
        assert [d["doc_id"] for d in f_list["documents"]] == ["fin_1"]

        g_list = await general_tools["list_documents"].handler({})
        assert g_list["total"] == 3

        # 2. papers 的 rag_search 即使查询财报词或显式传 filters={"domain": "finance"} 也绝不泄露 finance 文档
        p_res = await papers_tools["rag_search"].handler(
            {"query": "贵州茅台 营业收入", "filters": {"domain": "finance"}, "top_k": 5}
        )
        assert p_res["ok"] is True
        assert p_res["filters"]["domain"] == "papers"
        assert all(s["metadata"].get("domain") == "papers" for s in p_res["_sources"])

        # 3. papers 触发 filter_fallback（不存在的 year=1999）时仅放宽 year，必须保留 domain='papers'！
        p_fb = await papers_tools["rag_search"].handler(
            {"query": "transformer attention", "filters": {"year": 1999}, "top_k": 5}
        )
        assert p_fb["ok"] is True
        assert p_fb["filter_fallback"] is True
        assert p_fb["dropped_filters"] == {"year": 1999}
        assert p_fb["filters"] == {"domain": "papers"}
        assert p_fb["count"] > 0
        assert all(s["metadata"].get("domain") == "papers" for s in p_fb["_sources"])

        # 4. finance 触发 filter_fallback（不存在的 stock_code）时也绝不泄露 papers 文档！
        f_fb = await finance_tools["rag_search"].handler(
            {"query": "transformer attention 营收", "filters": {"stock_code": "999999"}, "top_k": 5}
        )
        assert f_fb["ok"] is True
        assert f_fb["filter_fallback"] is True
        assert f_fb["dropped_filters"] == {"stock_code": "999999"}
        assert f_fb["filters"] == {"domain": "finance"}
        assert f_fb["count"] == 1
        assert all(s["metadata"].get("domain") == "finance" for s in f_fb["_sources"])

        # 5. 验证 PapersPlugin.extract_query_filters 单篇路由与跨篇对比放行
        assert papers_plugin.extract_query_filters("Self-RAG 的 reflection tokens 有哪些？", store) == {
            "arxiv_id": "2310.11511"
        }
        assert papers_plugin.extract_query_filters("请解读 arXiv:1706.03762 的注意力公式", store) == {
            "arxiv_id": "1706.03762"
        }
        # 跨论文对比不得加单篇过滤
        assert (
            papers_plugin.extract_query_filters(
                "对比 Attention Is All You Need 和 Self-RAG 两篇论文", store
            )
            == {}
        )
    finally:
        vstore.close()
        store.close()


def test_fetch_arxiv_papers_mock(tmp_path: Path):
    """验证 arXiv 抓取器 Atom 解析、合法 PDF 下载、二次幂等跳过与非法响应拦截。"""
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/1706.03762v7</id>
        <title>Attention Is All You Need</title>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/9999.99999v1</id>
        <title>Broken Paper</title>
      </entry>
    </feed>
    """
    fake_pdf = b"%PDF-1.4\n" + b"A" * 4096

    def _handler(request: httpx.Request) -> httpx.Response:
        if "export.arxiv.org" in str(request.url):
            return httpx.Response(200, text=atom_xml)
        if "1706.03762.pdf" in str(request.url):
            return httpx.Response(200, content=fake_pdf)
        return httpx.Response(200, text="<html>Not a PDF</html>")

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        res1 = fetch_arxiv_papers(
            arxiv_ids=["1706.03762", "9999.99999"],
            output_dir=tmp_path,
            delay_seconds=0.0,
            http_client=client,
        )
        assert res1[0].status == "downloaded"
        assert Path(res1[0].file_path).exists()
        assert res1[1].status == "failed"

        # 二次抓取同一 ID 幂等跳过
        res2 = fetch_arxiv_papers(
            arxiv_ids=["1706.03762"],
            output_dir=tmp_path,
            delay_seconds=0.0,
            http_client=client,
        )
        assert res2[0].status == "exists"
    finally:
        client.close()


@pytest.mark.asyncio
async def test_fastapi_papers_routes_and_chat_stream_integration(tmp_path: Path):
    """FastAPI 集成测试：验证 /api/plugins 含 papers、/api/papers 动态路由与过滤、/api/documents?domain=papers 及 /api/chat/stream(domain=papers)。"""
    assert "papers" in list_plugin_names()

    class _MockPaperLLM:
        def __init__(self) -> None:
            self.step = 0

        async def structured_output(self, messages, schema_model, **kwargs):
            return (
                StructuredPaperSummary(
                    title="LoRA: Low-Rank Adaptation of Large Language Models",
                    authors="Edward J. Hu, Yelong Shen, Phillip Wallis et al.",
                    year=2022,
                    venue="ICLR",
                    research_problem="全量微调超大语言模型显存与存储开销极高。",
                    core_method="冻结预训练权重，在 Transformer 注意力层注入可训练低秩分解矩阵 A 和 B。",
                    datasets=["MNLI", "WikiSQL", "SAMSum"],
                    key_metrics=[
                        PaperMetricItem(
                            metric_name="Trainable Params Reduction",
                            dataset="GPT-3 175B",
                            value="10000x fewer",
                            source_page=1,
                        )
                    ],
                    limitations="难以在单次前向批处理中高效混合多个不同任务的 LoRA 适配器。",
                ),
                LLMResponse(content="{}", usage=TokenUsage(50, 30, 80)),
            )

        async def chat_stream_with_tools(
            self, messages: List[Dict[str, Any]], **kwargs: Any
        ) -> AsyncIterator[Dict[str, Any]]:
            self.step += 1
            if self.step == 1:
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        tool_calls=[
                            ToolCallRequest(
                                "tc_p1",
                                "query_papers_sql",
                                json.dumps(
                                    {
                                        "sql": "SELECT title, year, venue, arxiv_id FROM academic_papers"
                                    }
                                ),
                            )
                        ],
                        usage=TokenUsage(40, 15, 55),
                    ),
                }
            else:
                ans = "库内已收录 2022 年 ICLR 论文《LoRA: Low-Rank Adaptation of Large Language Models》(arXiv:2106.09685)，可将可训练参数量降低 10000x（第 1 页）。"
                yield {"type": "content", "delta": ans}
                yield {
                    "type": "done",
                    "response": LLMResponse(content=ans, usage=TokenUsage(60, 25, 85)),
                }

    pdf_path = _make_pdf(
        tmp_path / "2106.09685_LoRA.pdf",
        [
            (
                "Published as a conference paper at ICLR 2022\n"
                "LoRA: Low-Rank Adaptation of Large Language Models\n"
                "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu\n"
                "arXiv:2106.09685v2 [cs.CL] 16 Oct 2021\n"
                "Abstract\n"
                "LoRA freezes the pre-trained model weights and injects trainable rank decomposition matrices "
                "into each layer of the Transformer architecture, greatly reducing the number of trainable "
                "parameters by 10000x and GPU memory requirement by 3x compared to GPT-3 175B full fine-tuning."
            )
        ],
    )

    settings = Settings(
        storage_dir=tmp_path / "st",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = SQLiteStore(tmp_path / "m6_api.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    mock_llm = _MockPaperLLM()
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vstore,
        embedder=_FixedEmbedder(),
        llm_client=mock_llm,  # type: ignore[arg-type]
        upload_dir=tmp_path / "uploads",
        plugins=create_default_plugins(),
    )

    # 先通过 papers 插件入库一篇模拟论文
    pipe = IngestionPipeline(
        sqlite_store=store,
        vector_store=vstore,
        embedder=_FixedEmbedder(),
        plugin=container.get_plugin("papers"),
        llm_client=mock_llm,  # type: ignore[arg-type]
    )
    ing_res = await pipe.ingest_pdf(pdf_path, skip_structured=False)
    assert ing_res.status == "indexed"
    assert ing_res.plugin_result["status"] == "saved"
    assert ing_res.plugin_result["verified_metrics_count"] == 1
    container.retriever.refresh_bm25()

    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            # 1. /api/plugins 返回 papers 且带 doc_count
            r_pl = client.get("/api/plugins")
            assert r_pl.status_code == 200
            plugins_map = {p["name"]: p for p in r_pl.json()["plugins"]}
            assert "papers" in plugins_map
            assert plugins_map["papers"]["doc_count"] == 1
            assert plugins_map["finance"]["doc_count"] == 0

            # 2. /api/documents?domain=papers 精准过滤
            r_docs = client.get("/api/documents?domain=papers")
            assert r_docs.status_code == 200
            assert r_docs.json()["total"] == 1
            assert r_docs.json()["documents"][0]["domain"] == "papers"

            r_fin_docs = client.get("/api/documents?domain=finance")
            assert r_fin_docs.status_code == 200
            assert r_fin_docs.json()["total"] == 0

            # 3. 动态挂载路由 GET /api/papers 与参数过滤
            r_papers = client.get("/api/papers")
            assert r_papers.status_code == 200
            body = r_papers.json()
            assert body["total"] == 1
            assert body["items"][0]["arxiv_id"] == "2106.09685"
            assert body["items"][0]["venue"] == "ICLR"
            assert body["items"][0]["year"] == 2022
            assert body["items"][0]["datasets"] == ["MNLI", "WikiSQL", "SAMSum"]
            assert body["items"][0]["key_metrics"][0]["verified"] is True

            assert client.get("/api/papers?year=2022&venue=ICLR").json()["total"] == 1
            assert client.get("/api/papers?year=2017").json()["total"] == 0

            # 4. POST /api/chat/stream (domain="papers") 端到端 SSE 跑通
            with client.stream(
                "POST",
                "/api/chat/stream",
                json={
                    "question": "列出已入库的论文标题与年份",
                    "domain": "papers",
                    "mode": "hybrid",
                },
            ) as resp:
                assert resp.status_code == 200
                raw_sse = "".join(resp.iter_text())
            assert "event: trace_start" in raw_sse
            assert "event: tool_start" in raw_sse
            assert "query_papers_sql" in raw_sse
            assert "event: done" in raw_sse
            assert "LoRA" in raw_sse
    finally:
        vstore.close()
        store.close()
