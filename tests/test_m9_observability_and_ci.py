# -*- coding: utf-8 -*-
"""M9B 验收：OTel 风格 Span 采集、SQLite spans_json 幂等迁移、Agent 埋点落盘、CI 门禁与前端交互静态断言。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from src.core.agent.loop import AgentEngine
from src.core.agent.memory import ConversationMemory
from src.core.agent.tools import ToolRegistry, ToolSpec
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.observability import SpanCollector
from src.core.storage import SQLiteStore

ROOT = Path(__file__).resolve().parents[1]


# ---------- 1. SpanCollector ----------
def test_span_collector_nesting_tokens_and_cost():
    collector = SpanCollector(model="unit-model", pricing={"unit-model": (0.5, 1.5)})

    with collector.span("agent.run", kind="agent") as root:
        with collector.span("llm.chat", kind="llm", attrs={"step": 1}) as child:
            first_cost = collector.record_tokens(
                child, prompt_tokens=1000, completion_tokens=1000
            )
            assert first_cost == pytest.approx(2.0, abs=1e-9)
            second_cost = collector.record_tokens(child, prompt_tokens=1000)
            assert second_cost == pytest.approx(2.5, abs=1e-9)

    assert root.parent_id is None
    assert child.parent_id == root.span_id
    assert root.duration_ms > 0
    assert child.duration_ms > 0
    assert child.start_ms >= root.start_ms
    assert child.tokens == 3000
    assert child.prompt_tokens == 2000
    assert child.completion_tokens == 1000
    assert collector.total_tokens == 3000
    assert collector.total_cost_usd == pytest.approx(2.5, abs=1e-9)

    spans = collector.to_list()
    assert [s["name"] for s in spans] == ["agent.run", "llm.chat"]
    assert [s["start_ms"] for s in spans] == sorted(s["start_ms"] for s in spans)
    assert spans[1]["parent_id"] == spans[0]["span_id"]
    assert spans[1]["kind"] == "llm"
    assert json.dumps(spans)  # 可直接进 JSON


def test_span_collector_unknown_model_falls_back_without_error():
    collector = SpanCollector(model="totally-unknown-model")
    with collector.span("llm.chat", kind="llm") as span:
        collector.record_tokens(span, prompt_tokens=100, completion_tokens=100)
    assert span.est_cost_usd > 0
    assert span.tokens == 200


def test_span_collector_marks_error_and_reraises():
    collector = SpanCollector()
    with pytest.raises(RuntimeError, match="boom"):
        with collector.span("tool.fail", kind="tool") as span:
            raise RuntimeError("boom")

    assert span.status == "error"
    assert span.duration_ms >= 0
    listed = collector.to_list()
    assert listed[0]["status"] == "error"


def test_span_collector_explicit_start_end_api():
    collector = SpanCollector()
    root = collector.start_span("agent.run", kind="agent")
    tool_span = collector.start_span("tool.lookup", kind="tool")
    assert tool_span.parent_id == root.span_id
    collector.end_span(tool_span)
    collector.end_span(root)

    spans = collector.to_list()
    assert spans[0]["name"] == "agent.run"
    assert spans[0]["status"] == "ok"
    assert spans[1]["parent_id"] == spans[0]["span_id"]


# ---------- 2. SQLiteStore spans_json 幂等迁移 ----------
_LEGACY_TRACES_DDL = """
CREATE TABLE traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT,
    question TEXT NOT NULL,
    rewritten_query TEXT,
    tool_steps_json TEXT NOT NULL DEFAULT '[]',
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    ttft_ms REAL NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    error_message TEXT,
    grounding_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


def _make_legacy_trace_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(_LEGACY_TRACES_DDL)
        conn.execute(
            """
            INSERT INTO traces (
                trace_id, session_id, question, tool_steps_json, total_latency_ms,
                prompt_tokens, completion_tokens, total_tokens, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("tr_legacy", "s1", "老库问题", "[]", 12.5, 10, 5, 15, "ok", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()
    finally:
        conn.close()


def test_sqlite_store_migrates_legacy_trace_table_idempotently(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    _make_legacy_trace_db(db_path)

    store = SQLiteStore(db_path)
    try:
        cols = {row[1] for row in store.conn.execute("PRAGMA table_info(traces)").fetchall()}
        assert "spans_json" in cols

        legacy = store.list_traces()
        assert len(legacy) == 1
        assert legacy[0]["trace_id"] == "tr_legacy"
        assert legacy[0]["spans"] == []

        spans = [
            {
                "span_id": "sp1",
                "parent_id": None,
                "name": "agent.run",
                "kind": "agent",
                "start_ms": 0.0,
                "duration_ms": 8.0,
                "tokens": 0,
                "est_cost_usd": 0.0,
                "status": "ok",
                "attrs": {},
            }
        ]
        store.save_trace(
            trace_id="tr_new",
            session_id="s2",
            question="新问题",
            rewritten_query=None,
            tool_steps=[],
            total_latency_ms=9.0,
            prompt_tokens=1,
            completion_tokens=2,
            total_tokens=3,
            spans=spans,
        )
        by_id = {t["trace_id"]: t for t in store.list_traces()}
        assert by_id["tr_new"]["spans"] == spans
    finally:
        store.close()

    # 二次初始化：列已存在时幂等跳过，不抛异常
    store2 = SQLiteStore(db_path)
    try:
        by_id = {t["trace_id"]: t for t in store2.list_traces()}
        assert by_id["tr_new"]["spans"] == spans
        assert by_id["tr_legacy"]["spans"] == []
    finally:
        store2.close()


def test_sqlite_store_save_trace_defaults_to_empty_spans(tmp_path: Path):
    store = SQLiteStore(tmp_path / "fresh.db")
    try:
        store.save_trace(
            trace_id="tr_plain",
            session_id=None,
            question="无 span",
            rewritten_query=None,
            tool_steps=[],
            total_latency_ms=1.0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        )
        assert store.list_traces()[0]["spans"] == []
    finally:
        store.close()


# ---------- 3. AgentEngine 真实埋点并落盘 ----------
class _ScriptedLLM:
    """按脚本顺序返回响应的 Stub LLM（无网络、无外部 Key）。"""

    model = "gpt-4o-mini"

    def __init__(self, responses: List[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if not self._responses:
            return LLMResponse(content="兜底回答", usage=TokenUsage(5, 5, 10))
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_agent_engine_emits_spans_and_persists_them(tmp_path: Path):
    store = SQLiteStore(tmp_path / "agent.db")
    registry = ToolRegistry()

    async def _echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "echo": args.get("text", "")}

    registry.register(
        ToolSpec("echo_tool", "回显工具", {"type": "object", "properties": {}}, _echo)
    )

    llm = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[ToolCallRequest("tc1", "echo_tool", json.dumps({"text": "hi"}))],
                usage=TokenUsage(100, 20, 120),
            ),
            LLMResponse(content="最终回答：hi", usage=TokenUsage(80, 15, 95)),
        ]
    )

    engine = AgentEngine(
        llm_client=llm,  # type: ignore[arg-type]
        tool_registry=registry,
        memory=ConversationMemory(store),
        sqlite_store=store,
        max_steps=3,
    )

    try:
        result = await engine.run("测试问题", session_id="s_m9", domain="general")

        names = [s["name"] for s in result.spans]
        assert "agent.run" in names
        assert "llm.chat" in names
        assert "tool.echo_tool" in names

        root = next(s for s in result.spans if s["name"] == "agent.run")
        assert root["parent_id"] is None
        llm_span = next(s for s in result.spans if s["name"] == "llm.chat")
        assert llm_span["parent_id"] == root["span_id"]
        assert llm_span["tokens"] == 120
        assert llm_span["est_cost_usd"] > 0
        assert result.to_dict()["spans"] == result.spans

        traces = store.list_traces()
        assert traces, "trace 应已落盘"
        assert traces[0]["spans"] == result.spans
    finally:
        store.close()


# ---------- 4. GitHub Actions CI 门禁 ----------
def test_ci_workflow_has_python312_and_three_gates():
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists(), "CI 工作流文件缺失"
    raw = ci_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    assert isinstance(data, dict)
    triggers = data.get("on") or data.get(True)
    assert isinstance(triggers, dict)
    assert "push" in triggers and "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]

    job = data["jobs"]["test"]
    assert job["runs-on"] == "ubuntu-latest"

    raw_steps = json.dumps(job, ensure_ascii=False)
    assert "actions/checkout@v4" in raw_steps
    assert "actions/setup-python@v5" in raw_steps
    assert 'python-version: "3.12"' in raw
    assert "cache: pip" in raw

    runs = [str(step.get("run", "")) for step in job["steps"] if "run" in step]
    assert any("test_core_has_zero_domain_coupling" in r for r in runs), "缺少零领域耦合门禁"
    assert any(r.strip() == "python -m pytest -q" for r in runs), "缺少全量单测门禁"
    assert any("test_eval_framework" in r or "eval" in r for r in runs), "缺少离线 eval 冒烟门禁"

    assert "continue-on-error" not in raw
    assert "|| true" not in raw


# ---------- 5. 前端静态断言 ----------
def test_frontend_exposes_waterfall_and_deep_research_ui():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    for element_id in (
        "deep-research-toggle",
        "research-progress",
        "research-approval-card",
        "trace-waterfall",
    ):
        assert f'id="{element_id}"' in html, f"index.html 缺少 #{element_id}"

    for endpoint in ("/api/research/start", "/resume"):
        assert endpoint in js, f"app.js 缺少端点 {endpoint}"

    assert "function renderTraceWaterfall(" in js
    assert "alphalens_research_run_id" in js
    for kind in ("llm", "tool", "grounding"):
        assert f"span-kind-{kind}" in css, f"styles.css 缺少 {kind} 配色类"

    # 深度研究节点顺序与审批状态关键词
    for node in ("planner", "workers", "critic", "approval", "synthesizer"):
        assert f'data-node="{node}"' in html
    assert "waiting_approval" in js


@pytest.mark.asyncio
async def test_failed_tool_marks_span_status_error(tmp_path: Path):
    """工具异常被 ToolRegistry 捕获返回 ok=False 时，对应 Span 状态必须标红为 error。"""
    store = SQLiteStore(tmp_path / "err_tool.db")
    registry = ToolRegistry()

    async def _boom(_args: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("simulated tool crash")

    registry.register(
        ToolSpec("boom_tool", "故障工具", {"type": "object", "properties": {}}, _boom)
    )

    llm = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[ToolCallRequest("tc_err", "boom_tool", "{}")],
                usage=TokenUsage(20, 10, 30),
            ),
            LLMResponse(content="工具异常，已如实说明。", usage=TokenUsage(20, 10, 30)),
        ]
    )

    engine = AgentEngine(
        llm_client=llm,  # type: ignore[arg-type]
        tool_registry=registry,
        memory=ConversationMemory(store),
        sqlite_store=store,
        max_steps=3,
    )

    try:
        result = await engine.run("触发失败工具", session_id="s_err", domain="general")
        tool_spans = [s for s in result.spans if s["name"] == "tool.boom_tool"]
        assert len(tool_spans) == 1
        assert tool_spans[0]["status"] == "error"
        assert tool_spans[0]["attrs"]["ok"] is False
    finally:
        store.close()
