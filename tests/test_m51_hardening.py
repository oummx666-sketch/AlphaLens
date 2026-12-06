# -*- coding: utf-8 -*-
"""M5.1 专项工程加固验收测试：真解耦、SQL表级授权与超时熔断、真流式TTFT、并发安全、双写一致性与异步上传。"""
from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Sequence

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.api.server import create_app
from src.core.agent import (
    AgentEngine,
    ConversationMemory,
    ToolRegistry,
    ToolSpec,
    build_core_tools,
)
from src.core.agent.loop import _build_tool_message_payload
from src.core.config import PROJECT_ROOT, Settings
from src.core.domain import DomainPlugin
from src.core.embeddings.base import BaseEmbedder
from src.core.ingestion import IngestionPipeline
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.retrieval import (
    APIReranker,
    BM25Index,
    HybridRetriever,
    QdrantVectorStore,
)
from src.core.storage import SQLiteStore
from src.domains.finance.extractor import ensure_finance_schema
from src.domains.finance.sql_tool import execute_readonly_sql


class _DummyEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "dummy-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.8, 0.2, 0.1, 0.0] for _ in texts]


def _make_sample_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontname="china-s", fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def test_core_has_zero_domain_coupling():
    """静态架构红线：src/core/ 与 src/api/ 绝不允许硬编码垂直领域表/字段或反向依赖具体插件。"""
    core_dir = PROJECT_ROOT / "src" / "core"
    api_dir = PROJECT_ROOT / "src" / "api"
    core_forbidden = (
        "src.domains",
        "financial_metrics",
        "stock_code",
        "academic_papers",
        "arxiv_id",
        "FinancePlugin",
        "PapersPlugin",
    )
    for py_file in core_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in core_forbidden:
            assert token not in content, f"核心底座违规出现领域耦合 '{token}': {py_file}"

    api_forbidden = (
        "financial_metrics",
        "stock_code",
        "academic_papers",
        "arxiv_id",
        "FinancePlugin",
        "PapersPlugin",
        '"finance"',
        "'finance'",
        '"papers"',
        "'papers'",
    )
    for py_file in api_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in api_forbidden:
            assert token not in content, f"API 层违规出现领域硬编码 '{token}': {py_file}"


def test_custom_second_domain_plugin_mounts_without_touching_core_or_api(tmp_path: Path):
    """验证无需改动 src/core 或 src/api，即可动态挂载全新垂直领域插件及其专属 API 路由与工具。"""

    class _TechDocPlugin(DomainPlugin):
        @property
        def name(self) -> str:
            return "techdoc"

        @property
        def description(self) -> str:
            return "技术规范文档插件"

        def get_filter_hint(self) -> str:
            return '按模块版本过滤：{"module": "auth", "version": "v2"}'

        def extract_doc_metadata(self, pdf_path: Path, pages: List[Any]) -> Dict[str, Any]:
            return {"doc_label": f"TechSpec-{pdf_path.stem}", "module": "auth"}

        def get_tools(self, sqlite_store: SQLiteStore, hybrid_retriever=None) -> List[ToolSpec]:
            async def _ping(_args: Dict[str, Any]) -> Dict[str, Any]:
                return {"ok": True, "plugin": "techdoc"}

            return [ToolSpec("techdoc_ping", "ping techdoc plugin", {"type": "object"}, _ping)]

        def register_routes(self, app: Any, get_container: Any) -> None:
            @app.get("/api/techdoc/info")
            async def _info() -> Dict[str, Any]:
                c = get_container()
                return {"plugin": "techdoc", "docs": c.sqlite_store.get_stats()["documents"]}

    settings = Settings(
        storage_dir=tmp_path / "storage",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = SQLiteStore(tmp_path / "td.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vstore,
        embedder=_DummyEmbedder(),
        upload_dir=tmp_path / "uploads",
        plugins={"techdoc": _TechDocPlugin()},
    )
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            r_pl = client.get("/api/plugins")
            assert r_pl.status_code == 200
            assert [p["name"] for p in r_pl.json()["plugins"]] == ["techdoc"]

            r_info = client.get("/api/techdoc/info")
            assert r_info.status_code == 200
            assert r_info.json()["plugin"] == "techdoc"

            # 构建该领域的 Agent，确认核心工具描述已被动态替换且挂载了专属工具
            agent = container.build_agent(domain="techdoc")
            tool_names = agent.tool_registry.list_names()
            assert "techdoc_ping" in tool_names
            rag_spec = agent.tool_registry.get("rag_search")
            assert rag_spec is not None
            assert "module" in rag_spec.parameters["properties"]["filters"]["description"]
            assert "stock_code" not in rag_spec.parameters["properties"]["filters"]["description"]
    finally:
        vstore.close()
        store.close()


def test_sql_authorizer_blocks_cross_table_recursive_and_allows_replace(tmp_path: Path):
    """验证 SQLite set_authorizer 封死跨表越权与递归 CTE，同时不再误杀合法 REPLACE() 函数。"""
    db_path = tmp_path / "sec.db"
    store = SQLiteStore(db_path)
    ensure_finance_schema(store)
    store.ensure_session("s_secret", title="机密会话", domain="finance")
    store.append_message("s_secret", "user", "SECRET_PASSWORD_12345")
    with store.lock:
        store.conn.execute(
            """
            INSERT INTO financial_metrics (
                stock_code, period, company_name, report_type,
                revenue_yi, net_profit_yi, extraction_source, source_doc_id, updated_at
            ) VALUES ('000002', '2026Q3', '万科A', 'Q3', 1049.99, -239.44, 'rule', 'd1', '2026-12-05')
            """
        )
        store.conn.commit()
    store.close()

    # 1. 越权读会话/消息/系统表全部拒绝
    for evil_sql in [
        "SELECT content FROM messages",
        "SELECT * FROM sessions",
        "SELECT * FROM traces",
        "SELECT * FROM documents",
        "SELECT name FROM sqlite_master WHERE type='table'",
        "SELECT * FROM financial_metrics WHERE EXISTS (SELECT 1 FROM messages)",
    ]:
        res = execute_readonly_sql(db_path, evil_sql)
        assert res["ok"] is False, f"应拦截越权 SQL: {evil_sql}"
        assert "SECRET_PASSWORD_12345" not in json.dumps(res, ensure_ascii=False)

    # 2. 递归 CTE 死循环攻击被 Authorizer 直接拦截
    rec = execute_readonly_sql(
        db_path,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) SELECT x FROM cnt",
    )
    assert rec["ok"] is False

    # 3. 合法 REPLACE() 函数放行
    ok_res = execute_readonly_sql(
        db_path,
        "SELECT REPLACE(company_name, 'A', '') AS short_name, revenue_yi FROM financial_metrics",
    )
    assert ok_res["ok"] is True
    assert ok_res["rows"][0]["short_name"] == "万科"

    # 4. 慢查询笛卡尔积被 set_progress_handler 在超时期限内物理中断
    store2 = SQLiteStore(db_path)
    with store2.lock:
        store2.conn.executemany(
            """
            INSERT OR IGNORE INTO financial_metrics (
                stock_code, period, company_name, report_type,
                revenue_yi, net_profit_yi, extraction_source, source_doc_id, updated_at
            ) VALUES (?, '2025A', ?, 'A', 100.0, 10.0, 'rule', 'd2', '2026-12-05')
            """,
            [(f"60{i:04d}", f"公司{i}") for i in range(120)],
        )
        store2.conn.commit()
    store2.close()

    slow_res = execute_readonly_sql(
        db_path,
        (
            "SELECT COUNT(*) FROM financial_metrics a, financial_metrics b, "
            "financial_metrics c, financial_metrics d"
        ),
        timeout_seconds=0.1,
    )
    assert slow_res["ok"] is False
    assert "超时" in slow_res["error"] or "interrupted" in slow_res["error"].lower()


@pytest.mark.asyncio
async def test_true_streaming_tool_calling_ttft_and_valid_json_truncation(tmp_path: Path):
    """验证真流式 Tool Calling 实时推流、TTFT 落盘以及超长工具结果结构化截断保证合法 JSON。"""
    # 1. 验证超长工具输出永远产出合法 JSON
    huge_payload = {
        "ok": True,
        "snippets": [
            {"rank": i, "text": "很长的财报原文片段" * 200} for i in range(1, 15)
        ],
        "_sources": [{"chunk_id": "hidden"}],
    }
    encoded = _build_tool_message_payload(huge_payload, max_chars=900)
    parsed = json.loads(encoded)
    assert parsed["ok"] is True
    assert parsed.get("_truncated") is True
    assert "_sources" not in parsed

    # 2. 真流式 LLM Mock：第 1 步流式产出 tool_call，第 2 步逐 token 产出正文
    class _TrueStreamLLM:
        def __init__(self) -> None:
            self.step = 0

        async def chat_stream_with_tools(
            self, messages: List[Dict[str, Any]], **kwargs: Any
        ) -> AsyncIterator[Dict[str, Any]]:
            self.step += 1
            if self.step == 1:
                await asyncio.sleep(0.01)
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        tool_calls=[
                            ToolCallRequest("tc_s1", "echo_tool", json.dumps({"x": 42}))
                        ],
                        usage=TokenUsage(40, 15, 55),
                    ),
                }
            else:
                chunks = ["真流式", "首字", "立即", "到达", "：42"]
                for ch in chunks:
                    await asyncio.sleep(0.005)
                    yield {"type": "content", "delta": ch}
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        content="".join(chunks),
                        usage=TokenUsage(60, 20, 80),
                    ),
                }

    store = SQLiteStore(tmp_path / "stream.db")
    registry = ToolRegistry()

    async def _echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "value": args["x"]}

    registry.register(ToolSpec("echo_tool", "echo", {"type": "object"}, _echo))

    try:
        engine = AgentEngine(
            llm_client=_TrueStreamLLM(),  # type: ignore[arg-type]
            tool_registry=registry,
            memory=ConversationMemory(store),
            sqlite_store=store,
            max_steps=4,
            enable_query_rewrite=False,
        )
        token_deltas: List[str] = []
        done_result: Dict[str, Any] = {}
        async for ev in engine.run_stream("测试真流式", session_id="s_stream"):
            if ev["event"] == "token":
                token_deltas.append(ev["delta"])
            elif ev["event"] == "done":
                done_result = ev["result"]

        # 精确还原模型推流的 5 个原生 chunk，绝非按 24 字事后切片
        assert token_deltas == ["真流式", "首字", "立即", "到达", "：42"]
        assert done_result["ttft_ms"] > 0
        assert done_result["ttft_ms"] <= done_result["latency_ms"]
        traces = store.list_traces()
        assert traces[0]["ttft_ms"] == done_result["ttft_ms"]
    finally:
        store.close()


def test_sqlite_thread_safety_incremental_bm25_rerank_degraded_and_filter_fallback(tmp_path: Path):
    """验证 SQLite 并发线程安全、BM25 增量更新、Reranker 显式降级标记与 rag_search 过滤降级。"""
    store = SQLiteStore(tmp_path / "conc.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    embedder = _DummyEmbedder()

    try:
        store.upsert_document(
            doc_id="d1",
            source_path="/a.pdf",
            file_name="a.pdf",
            sha256="h1",
            domain="general",
            total_pages=1,
            chunk_count=2,
            metadata={"doc_label": "文档A"},
        )
        chunks_d1 = [
            {
                "chunk_id": f"d1:c{i}",
                "doc_id": "d1",
                "parent_id": None,
                "chunk_type": "child",
                "page_num": 1,
                "chunk_index": i,
                "text": f"测试新能源固态电池技术突破 第{i}段",
                "metadata": {"doc_label": "文档A"},
                "is_searchable": True,
            }
            for i in range(10)
        ]
        store.insert_chunks(chunks_d1)
        vstore.upsert_points(
            [c["chunk_id"] for c in chunks_d1],
            embedder.embed_texts([c["text"] for c in chunks_d1]),
            [c["metadata"] for c in chunks_d1],
        )

        # 1. 多线程并发读写 SQLite 无游标竞态报错
        def _worker(idx: int) -> int:
            got = store.get_chunks_by_ids([f"d1:c{idx % 10}", f"d1:c{(idx + 1) % 10}"])
            return len(got)

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = list(pool.map(_worker, range(40)))
        assert all(c == 2 for c in counts)

        # 2. BM25 按文档增量更新生效
        bm25 = BM25Index()
        bm25.build(chunks_d1)
        bm25.upsert_doc_chunks(
            "d2",
            [
                {
                    "chunk_id": "d2:c0",
                    "doc_id": "d2",
                    "parent_id": None,
                    "chunk_type": "child",
                    "page_num": 1,
                    "chunk_index": 0,
                    "text": "独家量子芯片架构白皮书核心指标",
                    "metadata": {"doc_label": "文档B"},
                    "is_searchable": True,
                }
            ],
        )
        hits = bm25.search("量子芯片", top_k=3)
        assert hits and hits[0].chunk_id == "d2:c0"

        # 3. Reranker 503 降级时显式上报 rerank_degraded=True
        err_client = httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down"))
        )
        retriever = HybridRetriever(
            sqlite_store=store,
            vector_store=vstore,
            embedder=embedder,
            bm25_index=bm25,
            reranker=APIReranker(api_key="k", http_client=err_client),
        )
        retriever._bm25_ready = True
        r_hits = retriever.search("固态电池", top_k=3, mode="hybrid_rerank", expand_parent=False)
        assert r_hits
        assert r_hits[0].rerank_degraded is True
        assert retriever.last_search_meta["rerank_degraded"] is True
        err_client.close()

        # 4. rag_search 过滤零命中时真实触发放宽兜底并标记 filter_fallback=True
        core_tools = {
            t.name: t
            for t in build_core_tools(sqlite_store=store, hybrid_retriever=retriever)
        }
        rag_res = asyncio.run(
            core_tools["rag_search"].handler(
                {"query": "固态电池", "filters": {"doc_label": "不存在的文档"}}
            )
        )
        assert rag_res["ok"] is True
        assert rag_res["filter_fallback"] is True
        assert rag_res["dropped_filters"] == {"doc_label": "不存在的文档"}
        assert rag_res["count"] > 0
    finally:
        vstore.close()
        store.close()


@pytest.mark.asyncio
async def test_dual_write_failure_marks_failed_and_async_upload_and_size_limit(tmp_path: Path):
    """验证 Qdrant 写失败时文档不会误标为 indexed，以及异步上传任务与文件体积 413 限制。"""
    pdf_path = _make_sample_pdf(
        tmp_path / "sample.pdf",
        "AlphaLens 双写一致性与异步上传任务测试文档。\n"
        "本段落用于确保 PDF 解析后能够切分出足够长度的可检索子块并触发向量写入，"
        "从而验证在 Qdrant 写入发生故障时，SQLite 文档状态准确回落为 failed 而不是 indexed，"
        "并在修复后能够通过重新入库完成双写状态收敛。",
    )
    store = SQLiteStore(tmp_path / "dw.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)

    class _FailingVectorStore(QdrantVectorStore):
        def upsert_points(self, *args: Any, **kwargs: Any) -> int:
            raise RuntimeError("simulated qdrant crash")

    bad_vstore = _FailingVectorStore(path=":memory:", vector_dim=4)
    try:
        pipe = IngestionPipeline(
            sqlite_store=store,
            vector_store=bad_vstore,
            embedder=_DummyEmbedder(),
        )
        with pytest.raises(RuntimeError, match="simulated qdrant crash"):
            await pipe.ingest_pdf(pdf_path, skip_structured=True)

        doc = store.get_document_by_source(str(pdf_path.resolve()))
        assert doc is not None
        assert doc["status"] == "failed"

        # 换回正常 vector_store，再次入库时绝不会被 SHA-256 误跳过，而是正常修复为 indexed
        good_pipe = IngestionPipeline(
            sqlite_store=store,
            vector_store=vstore,
            embedder=_DummyEmbedder(),
        )
        res = await good_pipe.ingest_pdf(pdf_path, skip_structured=True)
        assert res.status == "updated"
        doc_after = store.get_document_by_source(str(pdf_path.resolve()))
        assert doc_after is not None and doc_after["status"] == "indexed"
    finally:
        bad_vstore.close()
        vstore.close()
        store.close()

    # 测试异步上传 + 体积上限 413
    settings = Settings(
        storage_dir=tmp_path / "api_st",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        max_upload_mb=1,
        _env_file=None,
    )
    api_store = SQLiteStore(tmp_path / "api_async.db")
    api_vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    container = AppContainer(
        settings=settings,
        sqlite_store=api_store,
        vector_store=api_vstore,
        embedder=_DummyEmbedder(),
        upload_dir=tmp_path / "uploads",
    )
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            # 1. 超出 1MB 限制返回 413
            oversize = b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 128)
            r_big = client.post(
                "/api/documents/upload",
                files={"file": ("big.pdf", oversize, "application/pdf")},
                data={"domain": "general"},
            )
            assert r_big.status_code == 413

            # 2. 异步上传立即返回 202 + job_id，并可查询到最终 done 状态
            small_bytes = pdf_path.read_bytes()
            r_async = client.post(
                "/api/documents/upload_async",
                files={"file": ("async_doc.pdf", small_bytes, "application/pdf")},
                data={"domain": "general", "skip_structured": "true"},
            )
            assert r_async.status_code == 202
            job_id = r_async.json()["job_id"]

            final_job = None
            for _ in range(40):
                rj = client.get(f"/api/jobs/{job_id}")
                assert rj.status_code == 200
                final_job = rj.json()
                if final_job["status"] in ("done", "failed"):
                    break
                time.sleep(0.1)
            assert final_job is not None and final_job["status"] == "done"
            assert final_job["result"]["status"] == "indexed"
    finally:
        api_vstore.close()
        api_store.close()


@pytest.mark.asyncio
async def test_stream_intermediate_content_emits_token_reset_and_resets_ttft(tmp_path: Path):
    """验证模型在 tool_call 轮先吐出过渡语时，会发出 token_reset 且最终 TTFT 仅记正式回答首字。"""

    class _ChattyToolStreamLLM:
        def __init__(self) -> None:
            self.step = 0

        async def chat_stream_with_tools(self, messages: List[Dict[str, Any]], **kwargs: Any):
            self.step += 1
            if self.step == 1:
                yield {"type": "content", "delta": "我先帮您查一下"}
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        content="我先帮您查一下",
                        tool_calls=[ToolCallRequest("tc_1", "ping_tool", "{}")],
                        usage=TokenUsage(20, 10, 30),
                    ),
                }
            else:
                await asyncio.sleep(0.03)
                yield {"type": "content", "delta": "最终答案：OK"}
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        content="最终答案：OK",
                        usage=TokenUsage(30, 10, 40),
                    ),
                }

    store = SQLiteStore(tmp_path / "reset.db")
    reg = ToolRegistry()

    async def _ping(_args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True}

    reg.register(ToolSpec("ping_tool", "ping", {"type": "object"}, _ping))
    try:
        bg: set[asyncio.Task[Any]] = set()
        engine = AgentEngine(
            llm_client=_ChattyToolStreamLLM(),  # type: ignore[arg-type]
            tool_registry=reg,
            memory=ConversationMemory(store),
            sqlite_store=store,
            bg_tasks=bg,
        )
        events = []
        async for ev in engine.run_stream("测试过渡语重置", session_id="s_reset"):
            events.append(ev)
        ev_names = [e["event"] for e in events]
        assert "token_reset" in ev_names
        # 模拟前端收到 token_reset 后清空草稿缓冲
        buf = ""
        for e in events:
            if e["event"] == "token_reset":
                buf = ""
            elif e["event"] == "token":
                buf += e["delta"]
        done_ev = next(e for e in events if e["event"] == "done")
        assert buf == "最终答案：OK"
        assert done_ev["result"]["answer"] == "最终答案：OK"
        assert done_ev["result"]["ttft_ms"] >= 20.0
    finally:
        store.close()


def test_failed_doc_chunks_excluded_from_bm25_and_qdrant_thread_safe(tmp_path: Path):
    """验证 failed 文档不会进入可检索块/统计，且 QdrantVectorStore 多线程并发读写安全。"""
    store = SQLiteStore(tmp_path / "fail_filter.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    try:
        store.upsert_document(
            doc_id="d_fail",
            source_path="/fail.pdf",
            file_name="fail.pdf",
            sha256="hf",
            domain="general",
            total_pages=1,
            chunk_count=1,
            metadata={},
            status="failed",
        )
        store.insert_chunks(
            [
                {
                    "chunk_id": "d_fail:c0",
                    "doc_id": "d_fail",
                    "parent_id": None,
                    "chunk_type": "child",
                    "page_num": 1,
                    "chunk_index": 0,
                    "text": "不应进入BM25的失败文档分块",
                    "metadata": {},
                    "is_searchable": True,
                }
            ]
        )
        assert store.get_searchable_chunks() == []
        assert store.get_searchable_chunks_by_doc("d_fail") == []
        assert len(store.get_searchable_chunks_by_doc("d_fail", only_indexed=False)) == 1
        assert store.get_stats()["searchable_chunks"] == 0
        assert store.get_stats()["documents"] == 0

        # Qdrant 多线程并发读写无竞态
        vstore.upsert_points(
            [f"c{i}" for i in range(10)],
            [[0.8, 0.2, 0.1, 0.0] for _ in range(10)],
            [{"doc_id": "d_ok"} for _ in range(10)],
        )

        def _search_worker(_i: int) -> int:
            hits = vstore.search([0.8, 0.2, 0.1, 0.0], top_k=3)
            return len(hits)

        with ThreadPoolExecutor(max_workers=8) as pool:
            lens = list(pool.map(_search_worker, range(32)))
        assert all(n == 3 for n in lens)
    finally:
        vstore.close()
        store.close()
