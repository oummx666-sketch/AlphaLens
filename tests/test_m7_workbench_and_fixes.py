# -*- coding: utf-8 -*-
"""M7 通用可审计文档决策工作台与 8 项缺陷收口专项验收测试。"""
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
from src.core.agent import AgentEngine, ConversationMemory, ToolRegistry
from src.core.agent.calculator import build_calculator_tool
from src.core.config import Settings
from src.core.domain import GeneralPlugin
from src.core.embeddings.base import BaseEmbedder
from src.core.ingestion import IngestionPipeline
from src.core.ingestion.models import ParsedPage
from src.core.ingestion.pdf_parser import _page_has_borderless_table_signal
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore, execute_readonly_sql
from src.domains.papers import (
    PapersPlugin,
    extract_paper_metadata,
    fetch_arxiv_papers,
)
from src.domains.papers.extractor import (
    PaperMetricItem,
    verify_key_metrics_against_pages,
)
from src.domains.papers.plugin import _extract_title_aliases
from src.domains.registry import create_default_plugins


class _UnitEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "unit-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.7, 0.3, 0.0, 0.0] for _ in texts]


def _make_pdf_pages(path: Path, pages_text: Sequence[str]) -> Path:
    doc = pymupdf.open()
    for txt in pages_text:
        page = doc.new_page()
        rect = pymupdf.Rect(48, 56, page.rect.width - 48, page.rect.height - 56)
        page.insert_textbox(rect, txt, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def test_adaptive_borderless_table_signal_detection():
    """模块 1：验证页面级无框线表格信号检测（纯文本/日期/引用 False，多列数字行 >=3 True）。"""
    prose = (
        "This is a regular narrative paragraph explaining software architecture and design principles.\n"
        "It mentions version 2 and year 2026 in passing without forming any numeric table.\n"
        "2025年10月30日发布第1版，详见第 2.1 节与参考文献 [3, 4]。\n"
        "Page 1 of 12 discusses 10 items and 20 tests in plain prose.\n"
        "Another plain sentence with no numeric columns at all."
    )
    assert _page_has_borderless_table_signal(prose) is False

    borderless_table = (
        "Item          Qty     Unit Price     Total\n"
        "Server A      10      12,500.00      125,000.00\n"
        "Switch B      25      3,200.00       80,000.00\n"
        "Rack C        5       8,000.00       40,000.00\n"
    )
    assert _page_has_borderless_table_signal(borderless_table) is True


@pytest.mark.asyncio
async def test_general_plugin_out_of_box_summaries_sql_and_calculator(tmp_path: Path):
    """模块 1：任意未知领域 PDF 入库 general 域，自动建画像落 doc_summaries 并挂载只读 SQL 与计算器。"""
    pdf_path = _make_pdf_pages(
        tmp_path / "server_procurement_contract.pdf",
        [
            "设备采购合同协议\n"
            "合同编号：HT-2026-088\n"
            "甲方：星河科技有限公司\n"
            "乙方：蓝海硬件股份有限公司\n"
            "本合同总金额 245,000 元，质保期 36 个月，违约责任按日万分之五计算。"
        ],
    )
    store = SQLiteStore(tmp_path / "gen.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    try:
        plugin = GeneralPlugin()
        pipe = IngestionPipeline(
            sqlite_store=store,
            vector_store=vstore,
            embedder=_UnitEmbedder(),
            plugin=plugin,
        )
        res = await pipe.ingest_pdf(pdf_path, skip_structured=True)
        assert res.status == "indexed"
        assert res.metadata["doc_type"] == "合同协议"
        assert res.plugin_result["status"] == "saved"
        assert res.plugin_result["doc_type"] == "合同协议"

        # 挂载工具应含 query_general_docs_sql 与 python_calculator
        tools = {t.name: t for t in plugin.get_tools(store)}
        assert "query_general_docs_sql" in tools
        assert "python_calculator" in tools

        # 合法查 doc_summaries 放行，跨表查 messages 被 Authorizer 拦截
        ok_q = await tools["query_general_docs_sql"].handler(
            {"sql": "SELECT doc_type, page_count, title FROM doc_summaries"}
        )
        assert ok_q["ok"] is True
        assert ok_q["row_count"] == 1
        assert ok_q["rows"][0]["doc_type"] == "合同协议"

        evil_q = await tools["query_general_docs_sql"].handler(
            {"sql": "SELECT * FROM messages"}
        )
        assert evil_q["ok"] is False

        # 删除钩子清理 doc_summaries
        plugin.on_document_deleted(res.doc_id, store)
        after_q = execute_readonly_sql(
            store.db_path,
            "SELECT COUNT(*) AS cnt FROM doc_summaries",
            allowed_tables=frozenset({"doc_summaries"}),
        )
        assert after_q["ok"] is True and after_q["rows"][0]["cnt"] == 0
    finally:
        vstore.close()
        store.close()


@pytest.mark.asyncio
async def test_domain_scoped_idempotency_and_delete_document_lifecycle(tmp_path: Path):
    """模块 2：同一 PDF 跨领域上传不静默跳过（生成独立 doc_id），且 DELETE /api/documents/{doc_id} 级联清零。"""
    pdf_path = _make_pdf_pages(
        tmp_path / "2106.09685_test.pdf",
        [
            "LORA: LOW-RANK ADAPTATION OF LARGE LAN-\n"
            "GUAGE MODELS\n"
            "Edward Hu*, Yelong Shen*\n"
            "arXiv:2106.09685v2 [cs.CL] 16 Oct 2021\n"
            "Abstract\n"
            "LoRA freezes pre-trained weights and reduces trainable parameters by 10,000 times."
        ],
    )
    settings = Settings(
        storage_dir=tmp_path / "st",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = SQLiteStore(tmp_path / "life.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vstore,
        embedder=_UnitEmbedder(),
        upload_dir=tmp_path / "uploads",
        plugins=create_default_plugins(),
    )
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            raw_pdf = pdf_path.read_bytes()
            # 1. 先上传到 general 域
            r1 = client.post(
                "/api/documents/upload",
                files={"file": ("shared.pdf", raw_pdf, "application/pdf")},
                data={"domain": "general", "skip_structured": "true"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["status"] == "indexed"

            # 2. 同一份 PDF（相同 sha256）再上传到 papers 域（force=False），绝不跨领域跳过！
            r2 = client.post(
                "/api/documents/upload",
                files={"file": ("shared.pdf", raw_pdf, "application/pdf")},
                data={"domain": "papers", "skip_structured": "true"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["status"] == "indexed"
            assert d2["doc_id"] != d1["doc_id"]

            # 3. 同一份 PDF 在 papers 域重复上传才会幂等跳过
            r3 = client.post(
                "/api/documents/upload",
                files={"file": ("shared.pdf", raw_pdf, "application/pdf")},
                data={"domain": "papers", "skip_structured": "true"},
            )
            assert r3.status_code == 200
            assert r3.json()["status"] == "skipped"

            # 4. 验证 DELETE /api/documents/{doc_id} 级联清理业务表、Qdrant、SQLite 与 BM25
            assert client.get("/api/papers").json()["total"] == 1
            doc2_record = store.get_document_by_id(d2["doc_id"])
            assert doc2_record is not None
            assert Path(doc2_record["source_path"]).exists()
            r_del = client.delete(f"/api/documents/{d2['doc_id']}")
            assert r_del.status_code == 200
            assert r_del.json()["ok"] is True
            assert client.get("/api/papers").json()["total"] == 0
            assert vstore.count_by_doc_id(d2["doc_id"]) == 0
            assert store.get_document_by_id(d2["doc_id"]) is None
            assert not Path(doc2_record["source_path"]).parent.exists()
            # 不影响 general 域那一份
            assert store.get_document_by_id(d1["doc_id"]) is not None
            assert client.get("/api/general/summaries").json()["total"] == 1
            # 重复删除返 404
            assert client.delete(f"/api/documents/{d2['doc_id']}").status_code == 404
    finally:
        vstore.close()
        store.close()


@pytest.mark.asyncio
async def test_sse_parallel_same_name_tools_preserve_distinct_tool_call_id(tmp_path: Path):
    """模块 3：同一步并行调用多个同名工具时，tool_start 与 tool_end 透传唯一 tool_call_id 防止参数覆盖。"""

    class _ParallelCalcLLM:
        def __init__(self) -> None:
            self.step = 0

        async def chat_stream_with_tools(self, messages, **kwargs) -> AsyncIterator[Dict[str, Any]]:
            self.step += 1
            if self.step == 1:
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        tool_calls=[
                            ToolCallRequest("call_a", "python_calculator", json.dumps({"expression": "10 + 5"})),
                            ToolCallRequest("call_b", "python_calculator", json.dumps({"expression": "20 * 3"})),
                        ],
                        usage=TokenUsage(20, 10, 30),
                    ),
                }
            else:
                yield {"type": "content", "delta": "分别是 15 与 60。"}
                yield {
                    "type": "done",
                    "response": LLMResponse(content="分别是 15 与 60。", usage=TokenUsage(30, 10, 40)),
                }

    store = SQLiteStore(tmp_path / "tcid.db")
    reg = ToolRegistry()
    reg.register(build_calculator_tool())
    try:
        engine = AgentEngine(
            llm_client=_ParallelCalcLLM(),  # type: ignore[arg-type]
            tool_registry=reg,
            memory=ConversationMemory(store),
            sqlite_store=store,
            max_steps=3,
        )
        starts = []
        ends = []
        async for ev in engine.run_stream("并行计算", session_id="s_par"):
            if ev["event"] == "tool_start":
                starts.append((ev["tool_call_id"], ev["arguments"]))
            elif ev["event"] == "tool_end":
                ends.append((ev["tool_call_id"], ev["ok"]))
        assert starts == [
            ("call_a", {"expression": "10 + 5"}),
            ("call_b", {"expression": "20 * 3"}),
        ]
        assert ends == [("call_a", True), ("call_b", True)]
    finally:
        store.close()


def test_papers_four_fixes_banner_aliases_small_int_and_fetcher_magic(tmp_path: Path):
    """模块 4：验证论文插件 4 项精准修复（横幅清洗与断字拼接、路由器防误锁、小整数误放行拦截、fetcher %PDF 魔数校验）。"""
    # 1. 会议横幅与跨行连字符断字拼接
    p_iclr = ParsedPage(
        page_num=1,
        raw_text=(
            "Published as a conference paper at ICLR 2023\n"
            "REACT: SYNERGIZING REASONING AND ACTING IN\n"
            "LANGUAGE MODELS\n"
            "Shunyu Yao*,1, Jeffrey Zhao2, Dian Yu2\n"
            "1Princeton University\n"
            "Abstract\nWe explore reasoning and acting."
        ),
        clean_text="",
    )
    meta_iclr = extract_paper_metadata(Path("2210.03629_ReAct.pdf"), [p_iclr])
    assert "Published as a conference paper" not in meta_iclr["title"]
    assert meta_iclr["title"] == "REACT: SYNERGIZING REASONING AND ACTING IN LANGUAGE MODELS"

    p_lora = ParsedPage(
        page_num=1,
        raw_text=(
            "LORA: LOW-RANK ADAPTATION OF LARGE LAN-\n"
            "GUAGE MODELS\n"
            "Edward Hu*\n"
            "Yelong Shen*\n"
            "Microsoft Corporation\n"
            "Abstract\nLoRA reduces trainable parameters."
        ),
        clean_text="",
    )
    meta_lora = extract_paper_metadata(Path("2106.09685_LoRA.pdf"), [p_lora])
    assert meta_lora["title"] == "LORA: LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS"

    # 2. 别名收紧与对比问句不锁死单篇
    aliases_hyde = _extract_title_aliases("Precise Zero-Shot Dense Retrieval without Relevance Labels")
    assert all(a.lower() != "zero-shot" for a in aliases_hyde)
    aliases_lora = _extract_title_aliases("LoRA: Low-Rank Adaptation of Large Language Models")
    assert all(a.lower() != "low-rank" for a in aliases_lora)
    assert any(a.lower() == "lora" for a in aliases_lora)

    store = SQLiteStore(tmp_path / "route.db")
    try:
        store.upsert_document(
            doc_id="p_lora",
            source_path="/p/lora.pdf",
            file_name="lora.pdf",
            sha256="h_l",
            domain="papers",
            total_pages=10,
            chunk_count=1,
            metadata={
                "domain": "papers",
                "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                "arxiv_id": "2106.09685",
                "year": 2021,
            },
            status="indexed",
        )
        plugin = PapersPlugin()
        # 对比提问即使只识别出 1 篇也不应被单篇锁死
        assert plugin.extract_query_filters("对比 LoRA 和其他高效微调方法的差异", store) == {}
        # 单篇提问正常锁定
        assert plugin.extract_query_filters("LoRA 的核心公式是什么？", store) == {"arxiv_id": "2106.09685"}
    finally:
        store.close()

    # 3. 跨页回溯拦截孤立小整数撞车（例如幻觉值 "7" 不应因第 2 页引用 "[7]" 被放行）
    pages = [
        ParsedPage(page_num=1, raw_text="Abstract: Our method improves accuracy to 88.5%.", clean_text=""),
        ParsedPage(page_num=2, raw_text="Related Work: See prior work [7] and section 3.", clean_text=""),
    ]
    verified, flags = verify_key_metrics_against_pages(
        [
            PaperMetricItem(metric_name="Accuracy", dataset="Bench", value="88.5%", source_page=1),
            PaperMetricItem(metric_name="Fake Small Int", dataset="Bench", value="7", source_page=1),
            PaperMetricItem(metric_name="Qualitative", dataset="Bench", value="state of the art", source_page=1),
        ],
        pages,
    )
    true_verified = [m for m in verified if m.get("verified") is True]
    assert len(true_verified) == 1
    assert true_verified[0]["metric_name"] == "Accuracy"
    assert any("dropped_unverified_metric:Fake Small Int=7" in f for f in flags)

    # 4. fetcher 幂等跳过前校验 %PDF 魔数，覆盖历史上 >2KB 的损坏 HTML 伪文件
    corrupt_path = tmp_path / "1706.03762_corrupt.pdf"
    corrupt_path.write_bytes(b"<html><body>Error 503</body></html>" + b" " * 4096)
    valid_pdf = b"%PDF-1.4\n" + b"X" * 4096
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>http://arxiv.org/abs/1706.03762v7</id><title>Attention Is All You Need</title></entry>
    </feed>"""

    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text=atom_xml)
            if "export.arxiv.org" in str(req.url)
            else httpx.Response(200, content=valid_pdf)
        )
    )
    try:
        res = fetch_arxiv_papers(
            arxiv_ids=["1706.03762"],
            output_dir=tmp_path,
            delay_seconds=0.0,
            http_client=client,
        )
        assert res[0].status == "downloaded"
        assert Path(res[0].file_path).read_bytes()[:4] == b"%PDF"
    finally:
        client.close()


@pytest.mark.asyncio
async def test_read_page_tool_full_page_isolation_and_tiered_payload_budget(tmp_path: Path):
    """验证放宽工具回传预算保留完整父块，以及通用 read_page 整页精读与跨领域防串库拦截。"""
    from src.core.agent import build_core_tools
    from src.core.agent.loop import _build_tool_message_payload

    # 1. 默认 16000 预算下，5 条 1400 字父块不被一刀砍成 600 字
    medium_payload = {
        "ok": True,
        "snippets": [{"rank": i, "text": "A" * 1400} for i in range(1, 6)],
    }
    encoded = _build_tool_message_payload(medium_payload)
    parsed = json.loads(encoded)
    assert "_truncated" not in parsed
    assert len(parsed["snippets"][0]["text"]) == 1400

    # 2. read_page 完整返回整页 parent + table（不重复 child）且严守跨领域隔离
    store = SQLiteStore(tmp_path / "readpage.db")
    try:
        store.upsert_document(
            doc_id="p_doc",
            source_path="/p/selfrag.pdf",
            file_name="selfrag.pdf",
            sha256="hp",
            domain="papers",
            total_pages=15,
            chunk_count=3,
            metadata={"domain": "papers", "doc_label": "[2023] Self-RAG"},
            status="indexed",
        )
        store.upsert_document(
            doc_id="f_doc",
            source_path="/f/fin.pdf",
            file_name="fin.pdf",
            sha256="hf",
            domain="finance",
            total_pages=10,
            chunk_count=1,
            metadata={"domain": "finance", "doc_label": "财报文档"},
            status="indexed",
        )
        store.insert_chunks(
            [
                {
                    "chunk_id": "p_doc:p8:0",
                    "doc_id": "p_doc",
                    "parent_id": None,
                    "chunk_type": "parent",
                    "page_num": 8,
                    "chunk_index": 0,
                    "text": "Table 2 Top Half: Llama2-FT7B 48.7",
                    "metadata": {"domain": "papers"},
                    "is_searchable": False,
                },
                {
                    "chunk_id": "p_doc:c8:0",
                    "doc_id": "p_doc",
                    "parent_id": "p_doc:p8:0",
                    "chunk_type": "child",
                    "page_num": 8,
                    "chunk_index": 1,
                    "text": "DUPLICATE_CHILD_SHOULD_NOT_REPEAT",
                    "metadata": {"domain": "papers"},
                    "is_searchable": True,
                },
                {
                    "chunk_id": "p_doc:p8:1",
                    "doc_id": "p_doc",
                    "parent_id": None,
                    "chunk_type": "parent",
                    "page_num": 8,
                    "chunk_index": 2,
                    "text": "Table 2 Bottom Half: Self-RAG 7B 54.9 | Self-RAG 13B 55.8",
                    "metadata": {"domain": "papers"},
                    "is_searchable": False,
                },
                {
                    "chunk_id": "f_doc:c1:0",
                    "doc_id": "f_doc",
                    "parent_id": None,
                    "chunk_type": "child",
                    "page_num": 1,
                    "chunk_index": 0,
                    "text": "SECRET_FINANCE_DATA",
                    "metadata": {"domain": "finance"},
                    "is_searchable": True,
                },
            ]
        )

        papers_tools = {
            t.name: t
            for t in build_core_tools(
                sqlite_store=store,
                hybrid_retriever=None,  # type: ignore[arg-type]
                plugin=PapersPlugin(),
            )
        }
        assert "read_page" in papers_tools

        res_ok = await papers_tools["read_page"].handler(
            {"doc_id": "p_doc", "start_page": 8}
        )
        assert res_ok["ok"] is True
        page_text = res_ok["pages"][0]["text"]
        assert "Table 2 Top Half" in page_text
        assert "Self-RAG 13B 55.8" in page_text
        assert "DUPLICATE_CHILD_SHOULD_NOT_REPEAT" not in page_text

        # 跨领域越权读取 finance 文档必须被拦截
        res_deny = await papers_tools["read_page"].handler(
            {"doc_id": "f_doc", "start_page": 1}
        )
        assert res_deny["ok"] is False
        assert "越权拦截" in res_deny["error"]
        assert "SECRET_FINANCE_DATA" not in json.dumps(res_deny, ensure_ascii=False)
    finally:
        store.close()
