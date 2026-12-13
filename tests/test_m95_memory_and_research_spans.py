# -*- coding: utf-8 -*-
"""M9.5B 验收：跨会话工作区记忆 + 深度研究全链路 Span 落盘与跨重启续接 + 前端联动静态断言。"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from src.core.agent.deep_research import DeepResearchWorkflow
from src.core.agent.graph import SQLiteCheckpointer
from src.core.agent.tools import ToolRegistry, ToolSpec
from src.core.llm.client import LLMResponse, TokenUsage
from src.core.storage import SQLiteStore

ROOT = Path(__file__).resolve().parents[1]


class _StubLLM:
    """零费用 LLM：固定回包并带 TokenUsage，便于校验 Span token 汇总。"""

    def __init__(self, responses: Optional[List[str]] = None) -> None:
        self.responses = list(responses or [])
        self.calls: List[List[Dict[str, Any]]] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append(messages)
        content = self.responses.pop(0) if self.responses else "最终研报：证据 18.5 亿元。"
        return LLMResponse(
            content=content,
            usage=TokenUsage(prompt_tokens=120, completion_tokens=60, total_tokens=180),
            model="unit-model",
        )


def _plan(tool: str, count: int = 2) -> str:
    return json.dumps(
        {
            "tasks": [
                {"query": f"子问题 {index}", "tool": tool, "arguments": {"value": index}}
                for index in range(1, count + 1)
            ]
        },
        ensure_ascii=False,
    )


def _registry(handler: Any, name: str = "echo") -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec(name, "stub tool", {"type": "object"}, handler))
    return registry


async def _echo(args: Dict[str, Any]) -> Dict[str, Any]:
    await asyncio.sleep(0.01)
    return {
        "ok": True,
        "snippets": [{"text": f"证据 {args.get('value', '')} 18.5 亿元"}],
        "total": 1,
    }


# ---------- 1. workspace_memories ----------
def test_m95_memories_crud_search_and_domain_isolation(tmp_path: Path):
    store = SQLiteStore(tmp_path / "memories.db")
    try:
        alpha = store.save_memory(
            "alpha", "Alpha 域关键结论：营收同比 +18%", category="fact", metadata={"k": 1}
        )
        beta = store.save_memory("beta", "Beta 域关键结论：成本下降", category="note")

        assert alpha["memory_id"] and alpha["metadata"] == {"k": 1}
        assert [m["memory_id"] for m in store.list_memories("alpha")] == [alpha["memory_id"]]

        # 域内检索命中；跨域绝不泄漏
        assert [m["memory_id"] for m in store.search_memories("alpha", "营收")] == [
            alpha["memory_id"]
        ]
        assert store.search_memories("beta", "营收") == []
        assert store.search_memories("alpha", "成本") == []

        # 空 query 退化为 list_memories
        assert len(store.search_memories("alpha", "   ")) == 1

        # UPSERT 幂等：同 memory_id 覆盖内容但保留 created_at，且不产生重复行
        updated = store.save_memory(
            "alpha",
            "Alpha 域关键结论：营收同比 +20%",
            memory_id=alpha["memory_id"],
            category="fact",
        )
        assert updated["created_at"] == alpha["created_at"]
        assert updated["updated_at"] >= alpha["updated_at"]
        rows = store.list_memories("alpha")
        assert len(rows) == 1 and "+20%" in rows[0]["content"]

        # 大小写不敏感（ASCII）
        store.save_memory("alpha", "Gross Margin improved")
        assert len(store.search_memories("alpha", "gross margin")) == 1

        # 删除语义
        assert store.delete_memory(beta["memory_id"]) is True
        assert store.delete_memory(beta["memory_id"]) is False
        assert store.list_memories("beta") == []

        with pytest.raises(ValueError):
            store.save_memory("alpha", "   ")
    finally:
        store.close()


def test_m95_memories_autocreate_on_legacy_db_and_bad_metadata(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE traces (trace_id TEXT PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()

    store = SQLiteStore(db_path)
    try:
        tables = {
            row[0]
            for row in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "workspace_memories" in tables, "旧库初始化必须自动补建 workspace_memories"

        saved = store.save_memory("general", "旧库补建后可直接写入")
        store.conn.execute(
            "UPDATE workspace_memories SET metadata_json = '{broken' WHERE memory_id = ?",
            (saved["memory_id"],),
        )
        store.conn.commit()
        assert store.list_memories("general")[0]["metadata"] == {}
    finally:
        store.close()

    # 重复初始化幂等，不抛异常
    again = SQLiteStore(db_path)
    try:
        assert len(again.list_memories("general")) == 1
    finally:
        again.close()


# ---------- 2. 完整流转：Span + Trace 落盘 ----------
@pytest.mark.asyncio
async def test_m95_research_full_flow_writes_spans_and_trace(tmp_path: Path):
    store = SQLiteStore(tmp_path / "traces.db")
    cp = SQLiteCheckpointer(tmp_path / "graph.db")
    try:
        workflow = DeepResearchWorkflow(
            _StubLLM([_plan("echo", 2), "最终研报：证据 18.5 亿元。"]),  # type: ignore[arg-type]
            _registry(_echo),
            cp,
            sqlite_store=store,
        )
        result = await workflow.start("全链路落盘", domain="alpha", require_approval=False)

        assert result["status"] == "completed"
        names = [span["name"] for span in result["spans"]]
        for expected in ("deep_research.run", "planner", "workers", "critic", "synthesizer"):
            assert expected in names, f"缺少 span: {expected}"
        assert names.count("worker.task") == 2
        assert result["usage"]["total_tokens"] == 360
        assert any(span["tokens"] > 0 for span in result["spans"])

        traces = store.list_traces()
        assert len(traces) == 1
        trace = traces[0]
        assert trace["trace_id"] == result["trace_id"]
        assert trace["status"] == "ok"
        assert trace["domain"] == "alpha"
        assert trace["spans"] and len(trace["spans"]) == len(result["spans"])
        assert trace["total_tokens"] == 360
        assert trace["answer"] == result["answer"]
        assert trace["total_latency_ms"] >= 0
    finally:
        cp.close()
        store.close()


# ---------- 3. 跨重启 Span 续接（最关键） ----------
@pytest.mark.asyncio
async def test_m95_research_spans_continue_across_restart(tmp_path: Path):
    db_path = tmp_path / "restart_graph.db"
    store = SQLiteStore(tmp_path / "restart_traces.db")
    registry = _registry(_echo)
    try:
        first = DeepResearchWorkflow(
            _StubLLM([_plan("echo", 2)]),  # type: ignore[arg-type]
            registry,
            SQLiteCheckpointer(db_path),
            sqlite_store=store,
        )
        paused = await first.start("重启续接", domain="alpha", require_approval=True)
        assert paused["status"] == "waiting_approval"
        assert "deep_research.run" in [s["name"] for s in paused["spans"]]
        run_id = paused["run_id"]
        first.checkpointer.close()
        del first

        restarted = DeepResearchWorkflow(
            _StubLLM(["重启后的最终研报：证据 18.5 亿元。"]),  # type: ignore[arg-type]
            registry,
            SQLiteCheckpointer(db_path),
            sqlite_store=store,
        )
        result = await restarted.resume(run_id, approved=True)
        restarted.checkpointer.close()

        assert result["status"] == "completed"
        traces = store.list_traces()
        assert len(traces) == 1, "终态必须且只落一条 Trace"
        spans = traces[0]["spans"]
        names = [span["name"] for span in spans]

        # 重启前的 planner/workers/critic 与重启后的 synthesizer 必须同时存在
        for expected in ("planner", "workers", "critic", "synthesizer"):
            assert expected in names, f"合并后缺少 span: {expected}"
        assert names.count("deep_research.run") == 2, "每段重启各一条根 span"
        root_spans = [span for span in spans if span["name"] == "deep_research.run"]
        assert all(span["duration_ms"] > 0.0 for span in root_spans), f"根 span 耗时不能为 0: {root_spans}"

        starts = [span["start_ms"] for span in spans]
        assert starts == sorted(starts), "start_ms 必须单调不减"

        synth = next(span for span in spans if span["name"] == "synthesizer")
        pre_names = {"planner", "workers", "critic", "worker.task"}
        pre_end = max(
            span["start_ms"] + span["duration_ms"]
            for span in spans
            if span["name"] in pre_names
        )
        assert synth["start_ms"] >= pre_end, "重启后的时间轴必须接在前半段之后"
    finally:
        store.close()


# ---------- 4. cancelled 路径同样落盘 ----------
@pytest.mark.asyncio
async def test_m95_research_cancel_also_persists_trace(tmp_path: Path):
    store = SQLiteStore(tmp_path / "cancel_traces.db")
    cp = SQLiteCheckpointer(tmp_path / "cancel_graph.db")
    try:
        workflow = DeepResearchWorkflow(
            _StubLLM([_plan("echo", 2)]),  # type: ignore[arg-type]
            _registry(_echo),
            cp,
            sqlite_store=store,
        )
        paused = await workflow.start("取消也落盘", domain="beta", require_approval=True)
        assert paused["status"] == "waiting_approval"
        result = await workflow.resume(paused["run_id"], approved=False)

        assert result["status"] == "cancelled"
        traces = store.list_traces()
        assert len(traces) == 1
        trace = traces[0]
        assert trace["status"] == "cancelled"
        assert trace["answer"] is None
        names = [span["name"] for span in trace["spans"]]
        assert "approval_gate" in names
        assert "synthesizer" not in names
    finally:
        cp.close()
        store.close()


# ---------- 5. 前端静态断言 ----------
def test_m95_frontend_memory_panel_and_research_span_styles():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    assert 'id="memory-panel"' in html
    assert 'id="memoryList"' in html and 'id="memoryAddBtn"' in html

    for token in ("/api/memories", "DELETE", "renderTraceWaterfall", "loadMemories", "escHtml"):
        assert token in js, f"app.js 缺少 {token}"
    assert "记忆接口未就绪" in js
    assert "本次研究 Span 已写入 Trace" in js

    for role in ("planner", "critic", "approval", "synthesizer", "worker"):
        assert f".span-kind-{role}" in css, f"styles.css 缺少 .span-kind-{role}"
