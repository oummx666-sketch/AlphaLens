# -*- coding: utf-8 -*-
"""M9.6 Batch 2B：看板热路径异步下沉、DDL 只建一次、入库原子补偿与前端多运行隔离（全 Stub 零网络）。"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import pymupdf
import pytest
from fastapi import FastAPI

import src.core.domain as domain_module
import src.domains.finance.plugin as finance_plugin_module
import src.domains.papers.plugin as papers_plugin_module
from src.core.domain import DomainPlugin, GeneralPlugin
from src.core.embeddings.base import BaseEmbedder
from src.core.ingestion import IngestionPipeline
from src.core.storage import SQLiteStore
from src.domains.finance.plugin import FinancePlugin
from src.domains.papers.plugin import PapersPlugin

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 公共 Stub
class _DummyEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "dummy-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.8, 0.2, 0.1, 0.0] for _ in texts]


class _StubVectorStore:
    """内存向量库桩：可注入 upsert 抛错 / 少写点 / 实存点数虚报，用于验证补偿与点数核验。"""

    def __init__(self) -> None:
        self._points: Dict[str, Dict[str, Any]] = {}
        self.fail_upsert = False
        self.fail_delete = False
        self.count_deficit = 0

    def upsert_points(
        self,
        chunk_ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        payloads: Sequence[Dict[str, Any]],
        batch_size: int = 128,
    ) -> int:
        if self.fail_upsert:
            raise RuntimeError("simulated upsert failure")
        for cid, payload in zip(chunk_ids, payloads):
            self._points[str(cid)] = dict(payload)
        return len(chunk_ids)

    def delete_by_doc_id(self, doc_id: str) -> None:
        if self.fail_delete:
            raise RuntimeError("simulated delete failure")
        for cid, payload in list(self._points.items()):
            if str(payload.get("doc_id")) == doc_id:
                del self._points[cid]

    def count_by_doc_id(self, doc_id: str) -> int:
        real = sum(1 for p in self._points.values() if str(p.get("doc_id")) == doc_id)
        return max(real - self.count_deficit, 0)

    def close(self) -> None:
        self._points.clear()


def _make_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontname="china-s", fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def _long_text() -> str:
    return (
        "AlphaLens 入库补偿回归测试文档。\n"
        "本段落用于确保 PDF 解析后能够切出足够长度的可检索子块并触发向量写入，"
        "从而验证在 Qdrant 写入失败、实存点数不足或结构化抽取抛错时，"
        "文档状态都会准确回落为 failed 且不会残留任何孤儿向量。\n"
    ) * 4


class _StubDocPlugin(DomainPlugin):
    """最小领域桩：可切换是否在结构化抽取阶段抛错。"""

    def __init__(self, *, boom: bool = False) -> None:
        self._boom = boom
        self.ingested_calls = 0

    @property
    def name(self) -> str:
        return "stubdoc"

    async def on_document_ingested(
        self,
        *,
        doc_id: str,
        pdf_path: Path,
        pages: List[Any],
        metadata: Dict[str, Any],
        sqlite_store: SQLiteStore,
        llm_client: Any = None,
        skip_structured: bool = False,
    ) -> Dict[str, Any]:
        self.ingested_calls += 1
        if self._boom:
            raise RuntimeError("simulated structured extraction failure")
        return {"status": "saved"}


# --------------------------------------------------- P1-11：看板热路径异步下沉
class _SlowConn:
    """把每次 SQL 执行人为拖慢，用于探测事件循环是否被同步 SQLite 调用堵住。"""

    def __init__(self, real: Any, delay: float) -> None:
        self._real = real
        self._delay = delay

    def execute(self, sql: str, params: Any = ()) -> Any:
        time.sleep(self._delay)
        return self._real.execute(sql, params)

    def executescript(self, sql: str) -> Any:
        time.sleep(self._delay)
        return self._real.executescript(sql)

    def commit(self) -> Any:
        return self._real.commit()


def _route_endpoint(app: FastAPI, path: str) -> Any:
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"未注册路由 {path}")


async def _await_with_heartbeat(call: Any) -> tuple[Any, float, List[float]]:
    gaps: List[float] = []
    stop = asyncio.Event()

    async def heartbeat() -> None:
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.02)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    task = asyncio.create_task(heartbeat())
    started = time.perf_counter()
    try:
        result = await call()
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        await task
    return result, elapsed, gaps


async def _assert_loop_not_blocked(call: Any) -> Any:
    result, elapsed, gaps = await _await_with_heartbeat(call)
    assert elapsed >= 0.25, f"慢查询未真正发生在等待窗口内（{elapsed:.3f}s）"
    assert gaps, "心跳协程未采样"
    assert max(gaps) < 0.2, f"事件循环被同步 SQLite 调用堵住，最大心跳间隔 {max(gaps):.3f}s"
    return result


@pytest.mark.asyncio
async def test_general_summaries_route_offloads_sqlite_to_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = SQLiteStore(tmp_path / "summaries.db")
    monkeypatch.setattr(
        SQLiteStore, "conn", property(lambda self: _SlowConn(self._conn, 0.3))
    )
    app = FastAPI()
    GeneralPlugin().register_routes(app, lambda: SimpleNamespace(sqlite_store=store))
    endpoint = _route_endpoint(app, "/api/general/summaries")

    data = await _assert_loop_not_blocked(lambda: endpoint())
    assert data == {"total": 0, "items": []}
    store.close()


@pytest.mark.asyncio
async def test_finance_metrics_route_offloads_sqlite_to_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = SQLiteStore(tmp_path / "metrics.db")
    monkeypatch.setattr(
        SQLiteStore, "conn", property(lambda self: _SlowConn(self._conn, 0.3))
    )
    app = FastAPI()
    FinancePlugin().register_routes(app, lambda: SimpleNamespace(sqlite_store=store))
    endpoint = _route_endpoint(app, "/api/finance/metrics")

    data = await _assert_loop_not_blocked(lambda: endpoint(period=None))
    assert data["active_period"] == "ALL"
    assert data["periods"] == [] and data["items"] == [] and data["total"] == 0
    store.close()


@pytest.mark.asyncio
async def test_papers_route_offloads_sqlite_to_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = SQLiteStore(tmp_path / "papers.db")
    monkeypatch.setattr(
        SQLiteStore, "conn", property(lambda self: _SlowConn(self._conn, 0.3))
    )
    app = FastAPI()
    PapersPlugin().register_routes(app, lambda: SimpleNamespace(sqlite_store=store))
    endpoint = _route_endpoint(app, "/api/papers")

    data = await _assert_loop_not_blocked(lambda: endpoint(year=None, venue=None))
    assert data["active_venue"] == "ALL" and data["active_year"] is None
    assert data["years"] == [] and data["items"] == [] and data["total"] == 0
    store.close()


def test_get_tools_runs_schema_ddl_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = SQLiteStore(tmp_path / "ddl_once.db")
    counters = {"general": 0, "finance": 0, "papers": 0}

    real_general = domain_module.ensure_general_schema
    real_finance = finance_plugin_module.ensure_finance_schema
    real_papers = papers_plugin_module.ensure_papers_schema

    def _wrap(key: str, real: Any) -> Any:
        def _inner(sqlite_store: SQLiteStore) -> None:
            counters[key] += 1
            real(sqlite_store)

        return _inner

    monkeypatch.setattr(domain_module, "ensure_general_schema", _wrap("general", real_general))
    monkeypatch.setattr(
        finance_plugin_module, "ensure_finance_schema", _wrap("finance", real_finance)
    )
    monkeypatch.setattr(
        papers_plugin_module, "ensure_papers_schema", _wrap("papers", real_papers)
    )

    for _ in range(4):
        GeneralPlugin().get_tools(store)
        FinancePlugin().get_tools(store)
        PapersPlugin().get_tools(store)

    assert counters == {"general": 1, "finance": 1, "papers": 1}
    store.close()


# --------------------------------------------- P1-12：入库原子补偿与实存点数核验
def _pipeline(store: SQLiteStore, vector_store: Any, plugin: DomainPlugin) -> IngestionPipeline:
    return IngestionPipeline(
        sqlite_store=store,
        vector_store=vector_store,  # type: ignore[arg-type]
        embedder=_DummyEmbedder(),
        plugin=plugin,
    )


@pytest.mark.asyncio
async def test_upsert_failure_marks_failed_without_orphan_vectors(tmp_path: Path):
    store = SQLiteStore(tmp_path / "upsert_fail.db")
    vstore = _StubVectorStore()
    pdf = _make_pdf(tmp_path / "doc.pdf", _long_text())
    pipe = _pipeline(store, vstore, _StubDocPlugin())

    vstore.fail_upsert = True
    with pytest.raises(RuntimeError, match="simulated upsert failure"):
        await pipe.ingest_pdf(pdf, skip_structured=True)

    doc = store.get_document_by_source(str(pdf.resolve()))
    assert doc is not None and doc["status"] == "failed"
    assert vstore.count_by_doc_id(doc["doc_id"]) == 0
    assert store.get_searchable_chunks_by_doc(doc["doc_id"]) == []
    store.close()


@pytest.mark.asyncio
async def test_insufficient_persisted_points_marks_failed_never_indexed(tmp_path: Path):
    store = SQLiteStore(tmp_path / "count_short.db")
    vstore = _StubVectorStore()
    pdf = _make_pdf(tmp_path / "doc.pdf", _long_text())
    pipe = _pipeline(store, vstore, _StubDocPlugin())

    # 写入返回条数正常，但 Qdrant 侧实存点数少 1：必须以实存点数核验拦下，绝不置 indexed
    vstore.count_deficit = 1
    with pytest.raises(RuntimeError, match="实存点数"):
        await pipe.ingest_pdf(pdf, skip_structured=True)

    doc = store.get_document_by_source(str(pdf.resolve()))
    assert doc is not None
    assert doc["status"] == "failed"
    assert doc["status"] != "indexed"
    assert vstore.count_by_doc_id(doc["doc_id"]) == 0
    assert store.get_searchable_chunks_by_doc(doc["doc_id"]) == []
    store.close()


@pytest.mark.asyncio
async def test_retry_same_hash_after_failure_reingests_and_indexes(tmp_path: Path):
    store = SQLiteStore(tmp_path / "retry.db")
    vstore = _StubVectorStore()
    pdf = _make_pdf(tmp_path / "doc.pdf", _long_text())
    pipe = _pipeline(store, vstore, _StubDocPlugin())

    vstore.fail_upsert = True
    with pytest.raises(RuntimeError):
        await pipe.ingest_pdf(pdf, skip_structured=True)
    failed_doc = store.get_document_by_source(str(pdf.resolve()))
    assert failed_doc is not None and failed_doc["status"] == "failed"

    # 同哈希重试绝不能被 existing_by_hash["status"] == "indexed" 逻辑误跳过
    vstore.fail_upsert = False
    result = await pipe.ingest_pdf(pdf, skip_structured=True)
    assert result.status in ("indexed", "updated")
    assert result.searchable_chunks > 0

    doc = store.get_document_by_source(str(pdf.resolve()))
    assert doc is not None and doc["status"] == "indexed"
    assert vstore.count_by_doc_id(doc["doc_id"]) == result.searchable_chunks
    store.close()


@pytest.mark.asyncio
async def test_structured_extraction_failure_marks_failed_and_keeps_source(tmp_path: Path):
    store = SQLiteStore(tmp_path / "structured_fail.db")
    vstore = _StubVectorStore()
    source_dir = tmp_path / "uploads"
    source_dir.mkdir()
    pdf = _make_pdf(source_dir / "doc.pdf", _long_text())

    good_plugin = _StubDocPlugin()
    pipe = _pipeline(store, vstore, good_plugin)
    first = await pipe.ingest_pdf(pdf, skip_structured=True)
    assert first.status == "indexed"
    original_source = pdf.resolve()

    bad_plugin = _StubDocPlugin(boom=True)
    bad_pipe = _pipeline(store, vstore, bad_plugin)
    with pytest.raises(RuntimeError, match="simulated structured extraction failure"):
        await bad_pipe.ingest_pdf(pdf, force=True, skip_structured=True)

    doc = store.get_document_by_source(str(original_source))
    assert doc is not None and doc["status"] == "failed"
    assert doc["doc_id"] == first.doc_id
    # 已登记的有效源文件与其目录绝不能被失败清理分支误删
    assert original_source.exists()
    assert Path(doc["source_path"]).resolve() == original_source
    assert source_dir.exists()
    store.close()


# ------------------------------------------- P2-1 / P2-2：前端多运行隔离静态校验
def test_frontend_multi_run_isolation_and_honest_trace_hint():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    # 1. run_id 与活动卡片按 domain 隔离
    assert "alphalens_research_run_id_" in js
    assert "RESEARCH_STORAGE_PREFIX" in js
    assert "researchStorageKey(domain)" in js
    assert "state.researchCards" in js
    assert "readResearchRunId(domain)" in js
    # 2. start 透传 mode
    assert "modeSelect" in js and "mode: modeSelect.value" in js
    # 3. 恢复运行中的研究自动接上轮询
    assert "await pollResearchRun(runId, card, 0, domain)" in js
    # 4. resume 409 / 404 分支
    assert "res.status === 409" in js
    assert "另一处已提交审批" in js
    assert "err.detail" in js
    # 5. 诚实落盘提示（三态：已落盘 / 落盘失败 / 状态未知）与记忆切域保护
    assert "trace_persisted" in js
    assert "本次研究 Trace 落盘失败，仅展示内存 Span" in js
    assert "本次研究 Trace 落盘状态未知，当前仅展示内存 Span" in js
    assert "if (seq !== state.domainSeq) return;" in js

    node = shutil.which("node")
    if not node:
        pytest.skip("本机无 node，跳过 app.js 语法校验")
    proc = subprocess.run(
        [node, "--check", "web/app.js"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
