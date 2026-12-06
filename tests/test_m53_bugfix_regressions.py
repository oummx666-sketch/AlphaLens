# -*- coding: utf-8 -*-
"""针对深度审查揪出的 P0/P1/P2 真实工程 Bug 的回归测试锁死套件。"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pymupdf
import pytest
from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.api.server import create_app
from src.cli import _cmd_doctor
from src.core.agent import (
    AgentEngine,
    ConversationMemory,
    ToolRegistry,
    ToolSpec,
    build_core_tools,
    verify_answer_grounding,
)
from src.core.config import Settings
from src.core.embeddings.base import BaseEmbedder
from src.core.ingestion import IngestionPipeline
from src.core.llm.client import LLMResponse, TokenUsage
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore
from src.domains.finance.calc_tool import safe_calculate
from src.domains.finance.extractor import verify_metric_in_corpus
from src.domains.finance.plugin import FinancePlugin


class _SimpleEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "simple-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.6, 0.3, 0.1, 0.0] for _ in texts]


def _make_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.asyncio
async def test_grounding_strict_sign_trillion_scale_and_no_prompt_pollution(tmp_path: Path):
    """P0-1 回归：严守符号校验、支持万亿元换算、禁止用户提问或历史回复污染证据池。"""
    ev_neg = ['{"rows": [{"net_profit_yi": -239.44, "total_assets_yi": 578234.37}]}']

    # 1. 把亏损 -239.44 编成盈利 +239.44 或无负向语境正数 -> 必判无依据
    rep_flip = verify_answer_grounding("归母净利润盈利 239.44亿元。", ev_neg)
    assert rep_flip.unsupported_numbers == ["239.44亿元"]
    assert rep_flip.unsupported_rate == 1.0

    rep_plain_pos = verify_answer_grounding("归母净利润为 239.44亿元。", ev_neg)
    assert rep_plain_pos.unsupported_numbers == ["239.44亿元"]

    # 2. 明确负号或“亏损”语义 + 万亿元双向换算 -> 放行
    rep_ok = verify_answer_grounding(
        "归母净利润亏损 239.44亿元（即 -239.44亿元），总资产约 57.82万亿元。", ev_neg
    )
    assert rep_ok.total_numbers == 3
    assert rep_ok.unsupported_numbers == []

    # 3. 证据为正数，回答强行加负号 -> 必判无依据
    rep_pos_to_neg = verify_answer_grounding("归母净利润为 -128.50亿元。", ['{"net_profit_yi": 128.50}'])
    assert rep_pos_to_neg.unsupported_numbers == ["-128.50亿元"]

    # 4. extractor 原文回溯同样禁止把原文正数强加负号
    assert verify_metric_in_corpus("net_profit_yi", -6671.37, "营业收入 667,137 百万元") is None
    assert verify_metric_in_corpus("net_profit_yi", -64.20, "归母净利润 (64.20) 亿元") == "(64.20)"

    # 5. AgentEngine 绝不把用户提问/历史回复塞进 evidence_texts 自证编造数字
    class _EchoHallucinatingLLM:
        async def chat_stream_with_tools(self, messages: List[Dict[str, Any]], **kwargs: Any):
            ans = "是的，该公司营收为 9999.88亿元。"
            yield {"type": "content", "delta": ans}
            yield {"type": "done", "response": LLMResponse(content=ans, usage=TokenUsage(10, 10, 20))}

    store = SQLiteStore(tmp_path / "no_pollute.db")
    try:
        engine = AgentEngine(
            llm_client=_EchoHallucinatingLLM(),  # type: ignore[arg-type]
            tool_registry=ToolRegistry(),
            memory=ConversationMemory(store),
            sqlite_store=store,
        )
        res = await engine.run("这家公司营收是不是 9999.88亿元？", session_id="s_pollute")
        assert res.grounding["unsupported_numbers"] == ["9999.88亿元"]
        assert res.grounding["unsupported_rate"] == 1.0
    finally:
        store.close()


def test_web_force_reupload_same_pdf_reuses_doc_id_and_cleans_skipped_dir(tmp_path: Path):
    """P0-2 & P2-9 回归：Web 端 force=True 重传同一 PDF 复用旧 doc_id 不造双份，skipped 时回收临时目录。"""
    pdf = _make_pdf(
        tmp_path / "sample.pdf",
        "AlphaLens regression test document content. " * 20,
    )
    settings = Settings(
        storage_dir=tmp_path / "st",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = SQLiteStore(tmp_path / "web.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    upload_dir = tmp_path / "uploads"
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vstore,
        embedder=_SimpleEmbedder(),
        upload_dir=upload_dir,
    )
    app = create_app(container)
    try:
        with TestClient(app) as client:
            raw = pdf.read_bytes()
            r1 = client.post(
                "/api/documents/upload",
                files={"file": ("sample.pdf", raw, "application/pdf")},
                data={"domain": "general", "force": "false", "skip_structured": "true"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["status"] == "indexed"
            pts_after_first = vstore.count()
            assert pts_after_first > 0

            # 二次 force=False -> skipped，且临时 req_* 目录被清理（只剩 1 个目录）
            r2 = client.post(
                "/api/documents/upload",
                files={"file": ("sample.pdf", raw, "application/pdf")},
                data={"domain": "general", "force": "false", "skip_structured": "true"},
            )
            assert r2.status_code == 200
            assert r2.json()["status"] == "skipped"
            assert len(list(upload_dir.iterdir())) == 1

            # 三次 force=True -> 复用旧 doc_id 更新，文档数仍为 1 且 Qdrant 点数不翻倍
            r3 = client.post(
                "/api/documents/upload",
                files={"file": ("sample.pdf", raw, "application/pdf")},
                data={"domain": "general", "force": "true", "skip_structured": "true"},
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["status"] == "updated"
            assert d3["doc_id"] == d1["doc_id"]
            assert len(store.list_documents()) == 1
            assert vstore.count() == pts_after_first
    finally:
        vstore.close()
        store.close()


@pytest.mark.asyncio
async def test_dual_write_failure_rolls_back_qdrant_and_doctor_never_whitewashes_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0-3 回归：双写中途失败同步清理 Qdrant 残点；doctor 扫孤儿向量且绝不洗白 0 块 failed 文档。"""
    pdf = _make_pdf(tmp_path / "fail_doc.pdf", "Dual write partial failure content. " * 20)
    store = SQLiteStore(tmp_path / "dw.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)

    class _PartialFailVectorStore(QdrantVectorStore):
        def upsert_points(self, chunk_ids, vectors, payloads, batch_size=128):
            # 模拟写完第 1 条后突然抛异常，测试回滚能否清理残点
            super().upsert_points(chunk_ids[:1], vectors[:1], payloads[:1], batch_size=batch_size)
            raise RuntimeError("simulated mid-batch Qdrant failure")

    pvstore = _PartialFailVectorStore(path=":memory:", vector_dim=4)
    try:
        pipe = IngestionPipeline(
            sqlite_store=store,
            vector_store=pvstore,
            embedder=_SimpleEmbedder(),
        )
        with pytest.raises(RuntimeError, match="mid-batch"):
            await pipe.ingest_pdf(pdf, skip_structured=True)

        docs = store.list_documents(only_indexed=False)
        assert len(docs) == 1 and docs[0]["status"] == "failed"
        assert store.get_stats()["searchable_chunks"] == 0
        assert pvstore.count() == 0  # Qdrant 残点已被彻底回滚清理
    finally:
        pvstore.close()
        vstore.close()
        store.close()

    # 测试 cli doctor --fix：孤儿向量被清理，0 块 failed 文档绝不被洗白成 indexed
    st_dir = tmp_path / "doctor_st"
    s = Settings(
        storage_dir=st_dir,
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    s.ensure_dirs()
    dstore = SQLiteStore(s.sqlite_path)
    dvstore = QdrantVectorStore(path=s.qdrant_path, collection_name=s.qdrant_collection, vector_dim=4)
    try:
        dstore.upsert_document(
            doc_id="doc_failed_empty",
            source_path="/nonexist.pdf",
            file_name="broken.pdf",
            sha256="sha_broken",
            domain="general",
            total_pages=1,
            chunk_count=0,
            metadata={},
            status="failed",
        )
        # 故意写入孤儿向量（SQLite documents 中无此 doc_id）
        dvstore.upsert_points(
            ["orphan:c0"],
            [[0.5, 0.5, 0.0, 0.0]],
            [{"doc_id": "doc_orphan_ghost", "page_num": 1}],
        )
        assert "doc_orphan_ghost" in dvstore.list_doc_ids()
    finally:
        dvstore.close()
        dstore.close()

    monkeypatch.setattr("src.cli.get_settings", lambda: s)
    _cmd_doctor(argparse.Namespace(fix=True))

    dstore2 = SQLiteStore(s.sqlite_path)
    dvstore2 = QdrantVectorStore(path=s.qdrant_path, collection_name=s.qdrant_collection, vector_dim=4)
    try:
        broken_doc = dstore2.get_document_by_id("doc_failed_empty")
        assert broken_doc is not None
        assert broken_doc["status"] == "failed"  # 绝不被 0==0 洗白成 indexed
        assert dvstore2.count() == 0  # 孤儿向量已被清除
    finally:
        dvstore2.close()
        dstore2.close()


@pytest.mark.asyncio
async def test_list_documents_excludes_failed_and_calc_pow_guarded(tmp_path: Path):
    """P1-5 & P1-7 回归：list_documents 仅返回 indexed 文档；pow() 受 MAX_EXPONENT 与参数个数保护。"""
    store = SQLiteStore(tmp_path / "list.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    try:
        store.upsert_document(
            doc_id="d_ok",
            source_path="/ok.pdf",
            file_name="ok.pdf",
            sha256="h_ok",
            domain="general",
            total_pages=2,
            chunk_count=1,
            metadata={},
            status="indexed",
        )
        store.upsert_document(
            doc_id="d_fail",
            source_path="/fail.pdf",
            file_name="fail.pdf",
            sha256="h_fail",
            domain="general",
            total_pages=2,
            chunk_count=0,
            metadata={},
            status="failed",
        )
        assert len(store.list_documents(only_indexed=False)) == 2
        assert [d["doc_id"] for d in store.list_documents(only_indexed=True)] == ["d_ok"]

        tools = build_core_tools(sqlite_store=store, hybrid_retriever=None)  # type: ignore[arg-type]
        list_tool = next(t for t in tools if t.name == "list_documents")
        res = await list_tool.handler({})
        assert res["total"] == 1
        assert res["documents"][0]["doc_id"] == "d_ok"
    finally:
        vstore.close()
        store.close()

    # pow() 安全校验
    assert safe_calculate("pow(2, 10)") == 1024.0
    with pytest.raises(ValueError, match="幂指数超出安全限制"):
        safe_calculate("pow(10, 99999)")
    with pytest.raises(ValueError, match="仅支持两个参数"):
        safe_calculate("pow(2, 10, 5)")


def test_settings_use_rerank_default_sql_timeout_and_sse_single_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-7 & P2-8 回归：use_rerank_default/sql_query_timeout_seconds 生效，SSE 异常仅发 1 次 error。"""
    settings = Settings(
        storage_dir=tmp_path / "cfg_st",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        use_rerank_default=True,
        sql_query_timeout_seconds=0.75,
        _env_file=None,
    )
    monkeypatch.setattr("src.core.config.get_settings", lambda: settings)

    class _BoomLLM:
        async def chat_stream_with_tools(self, messages: List[Dict[str, Any]], **kwargs: Any):
            if False:
                yield {}
            raise RuntimeError("simulated upstream crash")

    store = SQLiteStore(tmp_path / "sse_err.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vstore,
        embedder=_SimpleEmbedder(),
        llm_client=_BoomLLM(),  # type: ignore[arg-type]
        upload_dir=tmp_path / "up",
    )
    app = create_app(container)
    try:
        # 1. 验证 FinancePlugin.get_tools 读取配置中的 sql_query_timeout_seconds
        fp = FinancePlugin()
        sql_tool = next(t for t in fp.get_tools(store, container.retriever) if t.name == "query_financial_sql")
        assert sql_tool.handler.__closure__ is not None
        closure_vals = [cell.cell_contents for cell in sql_tool.handler.__closure__]
        assert 0.75 in closure_vals

        # 2. 验证 use_rerank_default=True 时 build_agent(mode=None) 默认启用 hybrid_rerank
        agent = container.build_agent(domain="finance", mode=None)
        rag_tool = agent.tool_registry.get("rag_search")
        assert rag_tool is not None and rag_tool.handler.__closure__ is not None
        rag_closure = [cell.cell_contents for cell in rag_tool.handler.__closure__]
        assert "hybrid_rerank" in rag_closure

        # 3. 验证 SSE 流式异常只发 1 次 event: error（杜绝双发）
        with TestClient(app) as client:
            resp = client.post(
                "/api/chat/stream",
                json={"question": "触发异常", "domain": "finance"},
            )
            assert resp.status_code == 200
            err_events = [
                line for line in resp.text.splitlines() if line.strip() == "event: error"
            ]
            assert len(err_events) == 1
    finally:
        vstore.close()
        store.close()
