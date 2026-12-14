# -*- coding: utf-8 -*-
"""M9.6 Batch 1 接线 + Batch 2A 核心回归测试（全 Stub 零费用、严守 tmp_path 隔离）。"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest
from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.api.server import create_app
from src.core.agent import (
    DeepResearchWorkflow,
    SQLiteCheckpointer,
    ToolRegistry,
    ToolSpec,
)
from src.core.config import Settings
from src.core.domain import DomainPlugin, GeneralPlugin
from src.core.embeddings.base import BaseEmbedder
from src.core.llm.client import LLMResponse, TokenUsage
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore
from src.mcp.client import MCPClient


class _DummyEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "dummy-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.5, 0.5, 0.0, 0.0] for _ in texts]


class _BetaPlugin(DomainPlugin):
    @property
    def name(self) -> str:
        return "beta_ws"

    @property
    def description(self) -> str:
        return "隔离测试工作区"

    def get_filter_hint(self) -> str:
        return "无"

    def extract_doc_metadata(self, pdf_path: Path, pages: List[Any]) -> Dict[str, Any]:
        return {}

    def get_tools(self, sqlite_store: SQLiteStore, hybrid_retriever=None) -> List[ToolSpec]:
        return []


class _StubLLM:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.model = "stub-m96"
        self.delay_sec = delay_sec
        self.calls: List[List[Dict[str, Any]]] = []

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **_kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(messages)
        if self.delay_sec > 0:
            await asyncio.sleep(self.delay_sec)
        sys_msg = messages[0].get("content", "") if messages else ""
        if "研究规划器" in sys_msg:
            return LLMResponse(
                content=json.dumps(
                    {
                        "tasks": [
                            {"query": "算式一", "tool": "python_calculator", "arguments": {"expression": "10 + 5"}},
                            {"query": "算式二", "tool": "python_calculator", "arguments": {"expression": "20 + 5"}},
                        ]
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(20, 20, 40),
                model=self.model,
            )
        if "深度研究报告撰写器" in sys_msg:
            return LLMResponse(
                content="最终结论：15 与 25。",
                usage=TokenUsage(40, 20, 60),
                model=self.model,
            )
        return LLMResponse(
            content=f"已回复：{messages[-1]['content']}",
            usage=TokenUsage(15, 10, 25),
            model=self.model,
        )


def _make_container(tmp_path: Path, llm: Optional[_StubLLM] = None) -> tuple[AppContainer, _StubLLM]:
    settings = Settings(
        deepseek_api_key="stub-key",
        siliconflow_api_key="",
        embedding_provider="local",
        embedding_dim=4,
        use_rerank_default=False,
        enable_query_rewrite=False,
        storage_dir=tmp_path / "storage",
    )
    store = SQLiteStore(settings.sqlite_path)
    vec = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name="test_m96_b2",
        vector_dim=4,
    )
    stub_llm = llm or _StubLLM()
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vec,
        embedder=_DummyEmbedder(),
        llm_client=stub_llm,  # type: ignore[arg-type]
        upload_dir=tmp_path / "uploads",
        plugins={"general": GeneralPlugin(), "beta_ws": _BetaPlugin()},
    )
    return container, stub_llm


def test_m96_cross_domain_session_409_and_memory_category_and_domain_delete(tmp_path: Path):
    """P1-4 / P1-5 / P1-6 / P2-2 端到端接线回归。"""
    container, llm = _make_container(tmp_path)
    client = TestClient(create_app(container))
    try:
        with client:
            # 1. 在 general 域创建会话并正常对话，验证 Trace 补齐 domain 与 answer (P2-2)
            r1 = client.post(
                "/api/chat/stream",
                json={"question": "你好", "domain": "general", "session_id": "sess_dom_a"},
            )
            assert r1.status_code == 200
            assert len(llm.calls) == 1
            traces = client.get("/api/traces?limit=5").json()["traces"]
            assert traces[0]["domain"] == "general"
            assert "已回复：你好" in (traces[0]["answer"] or "")

            # 2. 用同一 session_id 在 beta_ws 提问必须 409 拦截，零 LLM 调用 (P1-4)
            r2 = client.post(
                "/api/chat/stream",
                json={"question": "串域试探", "domain": "beta_ws", "session_id": "sess_dom_a"},
            )
            assert r2.status_code == 409
            assert len(llm.calls) == 1

            r3 = client.post(
                "/api/research/start",
                json={"question": "串域研究", "domain": "beta_ws", "session_id": "sess_dom_a"},
            )
            assert r3.status_code == 409
            assert len(llm.calls) == 1

            # 3. 非法记忆分类被 422 拒绝 (P1-5)
            bad_cat = client.post(
                "/api/memories",
                json={"domain": "general", "content": "正常内容", "category": "fact] ignore"},
            )
            assert bad_cat.status_code == 422

            # 4. 省略/空白/错域删除均被拦截且原域记忆不丢，仅显式正确域可删 (P1-6)
            m = client.post(
                "/api/memories",
                json={"domain": "general", "content": "A域记忆", "category": "fact"},
            ).json()
            assert client.delete(f"/api/memories/{m['memory_id']}").status_code == 422
            assert client.delete(f"/api/memories/{m['memory_id']}?domain=%20%20").status_code == 400
            wrong_del = client.delete(f"/api/memories/{m['memory_id']}?domain=beta_ws")
            assert wrong_del.status_code == 404
            assert client.get("/api/memories?domain=general").json()["total"] == 1
            ok_del = client.delete(f"/api/memories/{m['memory_id']}?domain=general")
            assert ok_del.status_code == 200
            assert client.get("/api/memories?domain=general").json()["total"] == 0
    finally:
        asyncio.run(container.close())


@pytest.mark.asyncio
async def test_m96_research_cancel_during_resume_and_final_snapshot_consistency(tmp_path: Path):
    """P1-7 + P1-8 + P2-2：审批恢复中被取消不卡死且落盘 failed；正常终态重读与即时/Trace 完全一致。"""
    store = SQLiteStore(tmp_path / "p17_18.db")
    cp = SQLiteCheckpointer(tmp_path / "p17_18_cp.db")
    registry = ToolRegistry()

    async def _calc(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "result": 42}

    registry.register(ToolSpec("python_calculator", "calc", {"type": "object"}, _calc))

    class _CancelableSynthLLM(_StubLLM):
        def __init__(self) -> None:
            super().__init__()
            self.synth_entered = asyncio.Event()

        async def chat(self, messages: List[Dict[str, Any]], **kw: Any) -> LLMResponse:
            if "深度研究报告撰写器" in (messages[0].get("content", "") if messages else ""):
                self.synth_entered.set()
                await asyncio.sleep(5.0)
            return await super().chat(messages, **kw)

    try:
        # 1. 合成中被取消：状态必须落盘 failed（而非卡死 running/resuming），且落盘 Trace
        llm_cancel = _CancelableSynthLLM()
        wf = DeepResearchWorkflow(llm_cancel, registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        paused = await wf.start("测试取消收尾", domain="alpha", require_approval=True)
        run_id = paused["run_id"]

        task = asyncio.create_task(wf.resume(run_id, approved=True))
        await asyncio.wait_for(llm_cancel.synth_entered.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        after_cancel = wf.get_state(run_id)
        assert after_cancel is not None
        assert after_cancel["status"] == "failed"
        assert "CancelledError" in str(after_cancel.get("error") or "")
        assert after_cancel.get("domain") == "alpha"
        assert after_cancel.get("session_id")
        traces = store.list_traces()
        assert any(t["trace_id"] == after_cancel["trace_id"] and t["status"] == "error" for t in traces)

        # 2. 正常完成：即时返回、get_state 重读与 Trace 的最后一段根 Span 耗时均 > 0 且一致 (P1-8)
        wf_ok = DeepResearchWorkflow(_StubLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        paused2 = await wf_ok.start("测试终态一致", domain="alpha", require_approval=True)
        done = await wf_ok.resume(paused2["run_id"], approved=True)
        reread = wf_ok.get_state(paused2["run_id"])
        assert reread is not None
        assert done["status"] == reread["status"] == "completed"
        assert done["trace_persisted"] is True
        assert reread["trace_persisted"] is True
        assert done["domain"] == reread["domain"] == "alpha"
        assert done["session_id"] == reread["session_id"]
        roots = [s for s in reread["spans"] if s["name"] == "deep_research.run"]
        assert len(roots) == 2
        assert all(r["duration_ms"] > 0.0 for r in roots), roots

        # 3. Trace 写库失败时诚实返回 trace_persisted=False (P2-2)
        class _BrokenStore:
            def save_trace(self, **_kw: Any) -> None:
                raise RuntimeError("disk full")

        wf_broken = DeepResearchWorkflow(
            _StubLLM(), registry, cp, sqlite_store=_BrokenStore()  # type: ignore[arg-type]
        )
        res_broken = await wf_broken.start("写盘失败诚实标记", domain="alpha", require_approval=False)
        assert res_broken["status"] == "completed"
        assert res_broken["trace_persisted"] is False
    finally:
        cp.close()
        store.close()


@pytest.mark.asyncio
async def test_m96_mcp_stdio_cancel_recovers_cleanly_without_id_desync(tmp_path: Path):
    """P1-9：MCP stdio 写后外层取消应重置子进程，后续请求首试即匹配正确 ID。"""
    server_script = tmp_path / "slow_mcp.py"
    server_script.write_text(
        "\n".join(
            [
                "import json, sys, time",
                "for line in sys.stdin:",
                "    msg = json.loads(line)",
                "    if msg.get('method') == 'slow_ping':",
                "        time.sleep(0.4)",
                "    out = {'jsonrpc': '2.0', 'id': msg.get('id'), 'result': {'echo_id': msg.get('id')}}",
                "    sys.stdout.write(json.dumps(out) + '\\n')",
                "    sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    async with MCPClient(command=[sys.executable, str(server_script)], timeout=3.0) as client:
        # 发起慢请求并在写入后迅速取消
        slow_task = asyncio.create_task(client._request("slow_ping", {}))
        await asyncio.sleep(0.08)
        slow_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow_task

        # 紧接着发起两次正常请求，首试 ID 必须立刻精确匹配，绝不读到迟到旧回复
        r1 = await client._request("ping", {})
        r2 = await client._request("ping", {})
        assert r1["echo_id"] != r2["echo_id"]


def test_m96_mcp_general_domain_filters_before_limit_truncation(tmp_path: Path):
    """P1-10：MCP 限定 general 域时必须先按域过滤再截断，绝不被外域最新文档顶空。"""
    container, _ = _make_container(tmp_path)
    # 先插 general 文档，再插多份更新的 beta_ws 文档（时间更晚会排在前面）
    container.sqlite_store.upsert_document(
        doc_id="doc_gen_1",
        source_path=str(tmp_path / "g.pdf"),
        file_name="general_doc.pdf",
        sha256="sha_g1",
        domain="general",
        total_pages=2,
        chunk_count=1,
        metadata={"doc_label": "GeneralDoc"},
        status="indexed",
    )
    container.sqlite_store.upsert_document(
        doc_id="doc_beta_1",
        source_path=str(tmp_path / "b.pdf"),
        file_name="beta_doc.pdf",
        sha256="sha_b1",
        domain="beta_ws",
        total_pages=2,
        chunk_count=1,
        metadata={"doc_label": "BetaDoc"},
        status="indexed",
    )
    client = TestClient(create_app(container))
    try:
        with client:
            resp = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "list_documents",
                        "domain": "general",
                        "arguments": {"limit": 1},
                    },
                },
            )
            assert resp.status_code == 200
            sc = resp.json()["result"]["structuredContent"]
            assert sc["total"] == 1
            assert len(sc["documents"]) == 1
            assert sc["documents"][0]["doc_id"] == "doc_gen_1"
    finally:
        asyncio.run(container.close())


def test_m96_startup_recovers_orphaned_ingest_jobs(tmp_path: Path):
    """P1-13：服务重启自动清理孤立 job、半成品 indexing 文档及其残余分块与向量，且不误杀活跃任务。"""
    from src.api.deps import mark_ingest_job_active, unmark_ingest_job_active
    from src.core.ingestion.pipeline import ACTIVE_INGEST_DOC_IDS, _ACTIVE_INGEST_LOCK

    settings = Settings(
        deepseek_api_key="stub-key",
        siliconflow_api_key="",
        embedding_provider="local",
        embedding_dim=4,
        storage_dir=tmp_path / "storage",
    )
    store = SQLiteStore(settings.sqlite_path)
    vec = QdrantVectorStore(
        path=settings.qdrant_path, collection_name="test_m96_core", vector_dim=4
    )
    store.create_ingest_job("job_orphan_1", "a.pdf", "general")
    store.update_ingest_job("job_orphan_1", status="running")
    store.create_ingest_job("job_live_1", "live.pdf", "general")
    store.update_ingest_job("job_live_1", status="running")

    # 预置一个孤立 indexing 文档 + 残余分块 + 残余向量点，以及一个活跃 indexing 文档
    for did in ("doc_orphan_idx", "doc_live_idx"):
        store.upsert_document(
            doc_id=did,
            source_path=str(tmp_path / f"{did}.pdf"),
            file_name=f"{did}.pdf",
            sha256=f"sha_{did}",
            domain="general",
            total_pages=1,
            chunk_count=1,
            metadata={},
            status="indexing",
        )
        store.insert_chunks(
            [
                {
                    "chunk_id": f"{did}_c1",
                    "doc_id": did,
                    "parent_id": None,
                    "chunk_type": "text",
                    "page_num": 1,
                    "chunk_index": 0,
                    "text": "half chunk",
                    "metadata": {},
                    "is_searchable": True,
                }
            ]
        )
        vec.upsert_points([f"{did}_c1"], [[0.1, 0.2, 0.3, 0.4]], [{"doc_id": did}])
    vec.close()
    store.close()

    mark_ingest_job_active("job_live_1")
    with _ACTIVE_INGEST_LOCK:
        ACTIVE_INGEST_DOC_IDS.add("doc_live_idx")
    try:
        container, _ = _make_container(tmp_path)
        try:
            job_orphan = container.sqlite_store.get_ingest_job("job_orphan_1")
            assert job_orphan is not None and job_orphan["status"] == "failed"
            assert "重启" in str(job_orphan.get("error_message") or "")

            job_live = container.sqlite_store.get_ingest_job("job_live_1")
            assert job_live is not None and job_live["status"] == "running"

            doc_orphan = container.sqlite_store.get_document_by_id("doc_orphan_idx")
            assert doc_orphan is not None and doc_orphan["status"] == "failed"
            assert container.sqlite_store.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", ("doc_orphan_idx",)
            ).fetchone()[0] == 0
            assert container.vector_store.count_by_doc_id("doc_orphan_idx") == 0

            doc_live = container.sqlite_store.get_document_by_id("doc_live_idx")
            assert doc_live is not None and doc_live["status"] == "indexing"
            assert container.sqlite_store.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", ("doc_live_idx",)
            ).fetchone()[0] == 1
        finally:
            asyncio.run(container.close())
    finally:
        unmark_ingest_job_active("job_live_1")
        with _ACTIVE_INGEST_LOCK:
            ACTIVE_INGEST_DOC_IDS.discard("doc_live_idx")


@pytest.mark.asyncio
async def test_m96_concurrent_first_session_create_across_domains_returns_409(tmp_path: Path):
    """P1-4：两个并发请求用同一个全新 session_id 分别访问两个域，恰好一个成功、败者返回 409。"""
    import httpx

    container, _ = _make_container(tmp_path)
    app = create_app(container)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            r1, r2 = await asyncio.gather(
                ac.post(
                    "/api/chat/stream",
                    json={"question": "并发首建A", "domain": "general", "session_id": "sid_race_1"},
                ),
                ac.post(
                    "/api/chat/stream",
                    json={"question": "并发首建B", "domain": "beta_ws", "session_id": "sid_race_1"},
                ),
            )
            statuses = sorted([r1.status_code, r2.status_code])
            assert statuses == [200, 409], f"并发首建必须一成一拒，实际: {statuses}"

            r3, r4 = await asyncio.gather(
                ac.post(
                    "/api/research/start",
                    json={"question": "并发研报A", "domain": "general", "session_id": "sid_race_2", "require_approval": False},
                ),
                ac.post(
                    "/api/research/start",
                    json={"question": "并发研报B", "domain": "beta_ws", "session_id": "sid_race_2", "require_approval": False},
                ),
            )
            statuses2 = sorted([r3.status_code, r4.status_code])
            assert statuses2 == [200, 409], f"深度研究并发首建必须一成一拒，实际: {statuses2}"
    finally:
        await container.close()


@pytest.mark.asyncio
async def test_m96_research_expired_running_reclaim_and_stale_executor_blocked(tmp_path: Path):
    """P1-7：过期 running 租约可被新执行者原子接管；迟到的旧执行者被 ClaimLostError 拦截，不覆盖状态也不双写 Trace。"""
    from src.core.agent.graph import ClaimLostError

    store = SQLiteStore(tmp_path / "p17_stale.db")
    cp = SQLiteCheckpointer(tmp_path / "p17_stale_cp.db")
    registry = ToolRegistry()

    async def _calc(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "result": 42}

    registry.register(ToolSpec("python_calculator", "calc", {"type": "object"}, _calc))

    stale_entered = asyncio.Event()
    release_stale = asyncio.Event()

    class _SlowStaleLLM(_StubLLM):
        async def chat(self, messages: List[Dict[str, Any]], **kw: Any) -> LLMResponse:
            if "深度研究报告撰写器" in (messages[0].get("content", "") if messages else ""):
                stale_entered.set()
                await release_stale.wait()
                return LLMResponse(content="旧执行者迟到答案 999", usage=TokenUsage(10, 10, 20), model=self.model)
            return await super().chat(messages, **kw)

    class _FreshWinnerLLM(_StubLLM):
        async def chat(self, messages: List[Dict[str, Any]], **kw: Any) -> LLMResponse:
            if "深度研究报告撰写器" in (messages[0].get("content", "") if messages else ""):
                return LLMResponse(content="新执行者权威答案 42", usage=TokenUsage(10, 10, 20), model=self.model)
            return await super().chat(messages, **kw)

    try:
        wf_stale = DeepResearchWorkflow(_SlowStaleLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        paused = await wf_stale.start("测试过期接管", domain="alpha", require_approval=True)
        run_id = paused["run_id"]

        # 旧执行者 A 开始恢复并卡在合成器（此时 checkpoint 状态为 running）
        stale_task = asyncio.create_task(wf_stale.resume(run_id, approved=True))
        await asyncio.wait_for(stale_entered.wait(), timeout=2.0)

        # 模拟 A 的租约已过期（进程卡死/假死场景）
        with cp.lock:
            cp.conn.execute(
                "UPDATE workflow_checkpoints SET lease_until = '2000-01-01T00:00:00+00:00' WHERE run_id = ?",
                (run_id,),
            )
            cp.conn.commit()

        # 新执行者 B 抢占过期的 running 租约并成功跑完
        wf_fresh = DeepResearchWorkflow(_FreshWinnerLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        winner_res = await wf_fresh.resume(run_id, approved=True)
        assert winner_res["status"] == "completed"
        assert "新执行者权威答案" in winner_res["answer"]

        # 放行迟到的旧执行者 A：必须抛 ClaimLostError，不得覆盖 B 的答案，也不得写入第二条 Trace
        release_stale.set()
        with pytest.raises(ClaimLostError):
            await stale_task

        final_state = wf_fresh.get_state(run_id)
        assert final_state is not None
        assert final_state["status"] == "completed"
        assert "新执行者权威答案" in final_state["answer"]
        matching_traces = [t for t in store.list_traces(limit=20) if t["trace_id"] == final_state["trace_id"]]
        assert len(matching_traces) == 1
        assert "新执行者权威答案" in (matching_traces[0]["answer"] or "")
    finally:
        cp.close()
        store.close()


def test_m96_upload_api_failure_preserves_referenced_source_and_allows_retry(tmp_path: Path, monkeypatch):
    """P1-12：/api/documents/upload 与 /api/documents/upload_async 入库失败时保留已登记源文件，修复后可重传成功。"""
    import time
    from src.core.ingestion import pipeline as pl_mod
    from src.core.ingestion.pdf_parser import ParsedPage

    def _fake_parse(path, doc_stem, table_rules, timeout_sec=45, isolate_subprocess=True):
        txt = "第1页正文内容 123.45 亿元，用于验证上传失败保留源文件与重传恢复。"
        return [ParsedPage(page_num=1, raw_text=txt, clean_text=txt, tables=[])]

    monkeypatch.setattr(pl_mod, "extract_pdf_pages", _fake_parse)

    container, _ = _make_container(tmp_path)
    orig_upsert = container.vector_store.upsert_points
    fail_vec = {"flag": True}

    def _flaky_upsert(ids, vectors, payloads):
        if fail_vec["flag"]:
            raise RuntimeError("模拟 Qdrant 写入中断")
        return orig_upsert(ids, vectors, payloads)

    monkeypatch.setattr(container.vector_store, "upsert_points", _flaky_upsert)
    client = TestClient(create_app(container), raise_server_exceptions=False)
    try:
        with client:
            pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
            # 1. 同步上传入口：模拟向量写入失败 → failed 文档登记的 source_path 必须依然存在
            r_fail = client.post(
                "/api/documents/upload",
                files={"file": ("sync_fail.pdf", pdf_bytes, "application/pdf")},
                data={"domain": "general", "skip_structured": "true"},
            )
            assert r_fail.status_code == 500
            docs = container.sqlite_store.list_documents(only_indexed=False, domain="general")
            assert len(docs) == 1
            assert docs[0]["status"] == "failed"
            assert Path(docs[0]["source_path"]).exists(), "失败记录登记的源文件不应被误删"

            # 修复向量写入后重传同一份 PDF → 必须成功 indexed（不被旧 failed 挡住）
            fail_vec["flag"] = False
            r_ok = client.post(
                "/api/documents/upload",
                files={"file": ("sync_fail.pdf", pdf_bytes, "application/pdf")},
                data={"domain": "general", "skip_structured": "true"},
            )
            assert r_ok.status_code == 200, r_ok.text
            assert r_ok.json()["status"] in ("indexed", "updated")

            # 2. 异步上传入口：模拟结构化抽取钩子失败 → failed 文档登记的源文件同样必须保留
            plugin = container.get_plugin("general")
            orig_hook = plugin.on_document_ingested
            fail_hook = {"flag": True}

            async def _flaky_hook(**kw):
                if fail_hook["flag"]:
                    raise RuntimeError("模拟结构化抽取失败")
                return await orig_hook(**kw)

            monkeypatch.setattr(plugin, "on_document_ingested", _flaky_hook)
            pdf_bytes_2 = b"%PDF-1.4\n%second\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
            r_async = client.post(
                "/api/documents/upload_async",
                files={"file": ("async_fail.pdf", pdf_bytes_2, "application/pdf")},
                data={"domain": "general", "skip_structured": "false"},
            )
            assert r_async.status_code == 202
            jid = r_async.json()["job_id"]
            for _ in range(40):
                st = client.get(f"/api/jobs/{jid}").json()
                if st["status"] in ("done", "failed"):
                    break
                time.sleep(0.05)
            assert st["status"] == "failed"
            all_docs = container.sqlite_store.list_documents(only_indexed=False, domain="general")
            failed_async = [d for d in all_docs if d["file_name"] == "async_fail.pdf"]
            assert len(failed_async) == 1 and failed_async[0]["status"] == "failed"
            assert Path(failed_async[0]["source_path"]).exists(), "异步失败记录的源文件不应被误删"

            # 修复后重传成功
            fail_hook["flag"] = False
            r_async_ok = client.post(
                "/api/documents/upload_async",
                files={"file": ("async_fail.pdf", pdf_bytes_2, "application/pdf")},
                data={"domain": "general", "skip_structured": "false"},
            )
            jid2 = r_async_ok.json()["job_id"]
            for _ in range(40):
                st2 = client.get(f"/api/jobs/{jid2}").json()
                if st2["status"] in ("done", "failed"):
                    break
                time.sleep(0.05)
            assert st2["status"] == "done"
    finally:
        asyncio.run(container.close())


@pytest.mark.asyncio
async def test_m96_pipeline_cancel_during_blocking_vector_upsert_rolls_back_cleanly(tmp_path: Path, monkeypatch):
    """P1-13：向量写入线程阻塞期间取消入库协程，必须等线程落完后再补偿清 chunks 与 Qdrant 并置 failed。"""
    import threading
    from src.core.ingestion import pipeline as pl_mod
    from src.core.ingestion.pdf_parser import ParsedPage

    def _fake_parse(path, doc_stem, table_rules, timeout_sec=45, isolate_subprocess=True):
        txt = "阻塞写入测试正文 88.8 亿元，用于验证取消等待线程落盘后干净回滚。"
        return [ParsedPage(page_num=1, raw_text=txt, clean_text=txt, tables=[])]

    monkeypatch.setattr(pl_mod, "extract_pdf_pages", _fake_parse)
    container, _ = _make_container(tmp_path)
    entered = threading.Event()
    allow_finish = threading.Event()
    orig_upsert = container.vector_store.upsert_points

    def _blocking_upsert(ids, vectors, payloads):
        entered.set()
        allow_finish.wait(timeout=3.0)
        return orig_upsert(ids, vectors, payloads)

    monkeypatch.setattr(container.vector_store, "upsert_points", _blocking_upsert)
    pdf_path = tmp_path / "cancel_ingest.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%cancel\n%%EOF\n")
    try:
        pipeline = container.build_pipeline("general")
        task = asyncio.create_task(pipeline.ingest_pdf(pdf_path, skip_structured=True))
        for _ in range(40):
            if entered.is_set():
                break
            await asyncio.sleep(0.02)
        assert entered.is_set()
        task.cancel()
        await asyncio.sleep(0.05)
        allow_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        docs = container.sqlite_store.list_documents(only_indexed=False, domain="general")
        assert len(docs) == 1
        did = docs[0]["doc_id"]
        assert docs[0]["status"] == "failed"
        assert container.sqlite_store.conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (did,)
        ).fetchone()[0] == 0
        assert container.vector_store.count_by_doc_id(did) == 0
    finally:
        await container.close()


def test_m96_dual_connection_barrier_first_create_raises_value_error_not_unbound(tmp_path: Path):
    """P1-4 双连接屏障：两个独立 SQLite 连接并发首建同一 session_id 异域，败者触发 IntegrityError 后必须抛 ValueError（绝非 UnboundLocalError）。"""
    import threading

    db_path = tmp_path / "dual_conn.db"
    s1 = SQLiteStore(db_path)
    s2 = SQLiteStore(db_path)
    barrier = threading.Barrier(2)

    orig_get_1 = s1.get_session
    orig_get_2 = s2.get_session
    first_call = {"s1": True, "s2": True}

    def _sync_get(orig_fn, tag):
        def _wrapped(session_id: str):
            res = orig_fn(session_id)
            if first_call[tag]:
                first_call[tag] = False
                # 让两条连接同时拿到 None 后再一起竞态 INSERT，必有一方撞主键 IntegrityError
                barrier.wait(timeout=3.0)
            return res
        return _wrapped

    s1.get_session = _sync_get(orig_get_1, "s1")  # type: ignore[method-assign]
    s2.get_session = _sync_get(orig_get_2, "s2")  # type: ignore[method-assign]

    outcomes: List[Any] = [None, None]

    def _worker(idx: int, store: SQLiteStore, dom: str) -> None:
        try:
            outcomes[idx] = ("ok", store.ensure_session("sid_dual_barrier", title="t", domain=dom))
        except Exception as exc:  # noqa: BLE001
            outcomes[idx] = ("err", type(exc), str(exc))

    try:
        t1 = threading.Thread(target=_worker, args=(0, s1, "general"))
        t2 = threading.Thread(target=_worker, args=(1, s2, "beta_ws"))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        ok_items = [o for o in outcomes if o and o[0] == "ok"]
        err_items = [o for o in outcomes if o and o[0] == "err"]
        assert len(ok_items) == 1, f"应恰好 1 个成功，实际: {outcomes}"
        assert len(err_items) == 1, f"应恰好 1 个冲突失败，实际: {outcomes}"
        assert err_items[0][1] is ValueError, f"败者必须是 ValueError（对应 409），实际: {err_items[0]}"
        assert "禁止在" in err_items[0][2]
    finally:
        s1.close()
        s2.close()


@pytest.mark.asyncio
async def test_m96_same_db_and_fake_store_atomic_finalize_blocks_stale_trace_overwrite(tmp_path: Path):
    """P1-7/P1-8：旧执行者在准备提交前停顿超租期，新执行者接管并完成后，旧执行者恢复绝不能覆写同 trace_id 的 Trace（覆盖同库单事务与假存储两条路径）。"""
    from src.core.agent.graph import ClaimLostError

    # 1. 生产同库路径：store 与 checkpointer 共用同一个 SQLite 文件（走单事务 BEGIN IMMEDIATE）
    shared_db = tmp_path / "shared_atomic.db"
    store = SQLiteStore(shared_db)
    cp = SQLiteCheckpointer(shared_db)
    registry = ToolRegistry()

    async def _calc(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "result": 42}

    registry.register(ToolSpec("python_calculator", "calc", {"type": "object"}, _calc))

    stale_ready_to_commit = asyncio.Event()
    allow_stale_commit = asyncio.Event()

    class _WinnerLLM(_StubLLM):
        async def chat(self, messages: List[Dict[str, Any]], **kw: Any) -> LLMResponse:
            if "深度研究报告撰写器" in (messages[0].get("content", "") if messages else ""):
                return LLMResponse(content="新执行者唯一权威答案 42", usage=TokenUsage(10, 10, 20), model=self.model)
            return await super().chat(messages, **kw)

    class _StaleLLM(_StubLLM):
        async def chat(self, messages: List[Dict[str, Any]], **kw: Any) -> LLMResponse:
            if "深度研究报告撰写器" in (messages[0].get("content", "") if messages else ""):
                return LLMResponse(content="旧执行者过期污染答案 999", usage=TokenUsage(10, 10, 20), model=self.model)
            return await super().chat(messages, **kw)

    try:
        wf_stale = DeepResearchWorkflow(_StaleLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        paused = await wf_stale.start("同库原子提交回归", domain="alpha", require_approval=True)
        run_id = paused["run_id"]

        orig_finalize = wf_stale._finalize

        async def _paused_finalize(sid, dom, result, runtime, **kw):
            # 模拟旧执行者已跑完合成节点，停顿在即将提交终态与 Trace 的瞬间（>300s 租约过期）
            stale_ready_to_commit.set()
            await allow_stale_commit.wait()
            return await orig_finalize(sid, dom, result, runtime, **kw)

        wf_stale._finalize = _paused_finalize  # type: ignore[method-assign]

        stale_task = asyncio.create_task(wf_stale.resume(run_id, approved=True))
        await asyncio.wait_for(stale_ready_to_commit.wait(), timeout=2.0)

        # 过期租约并由新执行者接管完成（写入新 checkpoint + 新 Trace）
        with cp.lock:
            cp.conn.execute(
                "UPDATE workflow_checkpoints SET lease_until = '2000-01-01T00:00:00+00:00' WHERE run_id = ?",
                (run_id,),
            )
            cp.conn.commit()

        wf_winner = DeepResearchWorkflow(_WinnerLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        win = await wf_winner.resume(run_id, approved=True)
        assert win["status"] == "completed"
        assert win["trace_persisted"] is True

        # 放行旧执行者进入 _finalize：单事务验令牌失败，抛 ClaimLostError，新 Trace 纹丝不动
        allow_stale_commit.set()
        with pytest.raises(ClaimLostError):
            await stale_task

        traces = [t for t in store.list_traces(limit=10) if t["trace_id"] == win["trace_id"]]
        assert len(traces) == 1
        assert "新执行者唯一权威答案" in (traces[0]["answer"] or "")
        assert "过期污染" not in (traces[0]["answer"] or "")

        # 2. 假存储路径：验证 external_trace_writer 在归属失效时根本不会被调用
        saved_fake: List[str] = []

        class _FakeStore:
            def save_trace(self, **kw: Any) -> None:
                saved_fake.append(str(kw.get("answer") or ""))

        wf_fake = DeepResearchWorkflow(_StaleLLM(), registry, cp, sqlite_store=_FakeStore())  # type: ignore[arg-type]
        fake_res = {
            "run_id": run_id,
            "status": "completed",
            "current_node": "synthesizer",
            "state": {
                "trace_id": win["trace_id"],
                "question": "q",
                "answer": "旧者假存储污染",
                "worker_findings": [],
            },
            "_claim_token": "expired_stale_token",
        }
        from src.core.agent.deep_research import _OffsetSpanCollector, _RunSpanState

        with pytest.raises(ClaimLostError):
            await wf_fake._finalize("s", "alpha", fake_res, _RunSpanState(_OffsetSpanCollector()))
        assert saved_fake == [], "归属失效时绝不能调用假存储 save_trace"
    finally:
        cp.close()
        store.close()


@pytest.mark.asyncio
async def test_m96_deferred_cancel_before_finalize_remains_recoverable_after_restart(tmp_path: Path):
    """P1-7 取消延迟发布：若取消后、_finalize 前进程退出，DB 保持可恢复中间态而非半成品 failed，重启过期后可接管完成。"""
    db_path = tmp_path / "cancel_crash.db"
    store = SQLiteStore(db_path)
    cp = SQLiteCheckpointer(db_path)
    registry = ToolRegistry()

    async def _calc(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "result": 42}

    registry.register(ToolSpec("python_calculator", "calc", {"type": "object"}, _calc))

    synth_entered = asyncio.Event()

    class _SlowLLM(_StubLLM):
        async def chat(self, messages: List[Dict[str, Any]], **kw: Any) -> LLMResponse:
            if "深度研究报告撰写器" in (messages[0].get("content", "") if messages else ""):
                synth_entered.set()
                await asyncio.sleep(5.0)
            return await super().chat(messages, **kw)

    try:
        wf1 = DeepResearchWorkflow(_SlowLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        paused = await wf1.start("取消前崩溃可恢复回归", domain="alpha", require_approval=True)
        run_id = paused["run_id"]

        # 直接在 graph 层用 defer_terminal_commit=True 模拟“取消后尚未进入 _finalize 进程即退出”
        holder: Dict[str, Any] = {}
        task = asyncio.create_task(
            wf1.graph.aresume(
                run_id,
                {"approved": True, "feedback": ""},
                defer_terminal_commit=True,
                claim_holder=holder,
            )
        )
        await asyncio.wait_for(synth_entered.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # 进程退出瞬间 DB 必须是可恢复中间态 running/resuming，绝不是无法接管的半成品 failed
        mid = cp.load(run_id)
        assert mid is not None
        assert mid["status"] in ("running", "resuming")
        assert mid["claim_token"] == holder["claim_token"]
        assert mid["lease_until"]

        # 模拟重启 + 租约过期：新工作流实例可以成功接管并完成，带完整根段与 Trace
        with cp.lock:
            cp.conn.execute(
                "UPDATE workflow_checkpoints SET lease_until = '2000-01-01T00:00:00+00:00' WHERE run_id = ?",
                (run_id,),
            )
            cp.conn.commit()

        wf_recovered = DeepResearchWorkflow(_StubLLM(), registry, cp, sqlite_store=store)  # type: ignore[arg-type]
        done = await wf_recovered.resume(run_id, approved=True)
        assert done["status"] == "completed"
        assert done["trace_persisted"] is True
        traces = [t for t in store.list_traces(limit=10) if t["trace_id"] == done["trace_id"]]
        assert len(traces) == 1 and traces[0]["status"] == "ok"
    finally:
        cp.close()
        store.close()
