# -*- coding: utf-8 -*-
"""M9A：显式状态图、真并行、核验回退与 SQLite 重启续跑验收。"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from src.core.agent.deep_research import DeepResearchWorkflow
from src.core.agent.graph import SQLiteCheckpointer
from src.core.agent.tools import ToolRegistry, ToolSpec
from src.core.llm.client import LLMResponse


class _StubLLM:
    def __init__(self, responses: Optional[List[str]] = None) -> None:
        self.responses = list(responses or [])
        self.calls: List[List[Dict[str, Any]]] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append(messages)
        content = self.responses.pop(0) if self.responses else "最终研报：证据充分，结论可靠。"
        return LLMResponse(content=content)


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


@pytest.mark.asyncio
async def test_m9_complete_flow_and_invalid_planner_json_fallback(tmp_path: Path):
    async def echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": True,
            "text": f"证据 {args.get('value', '')}",
            "_sources": [{"chunk_id": "same", "source": "stub", "page": 1}],
        }

    llm = _StubLLM(["不是合法 JSON", "最终研报：两项证据相互印证。"])
    workflow = DeepResearchWorkflow(
        llm, _registry(echo), SQLiteCheckpointer(tmp_path / "complete.db")  # type: ignore[arg-type]
    )
    result = await workflow.start("验证完整流转", require_approval=False)

    assert result["status"] == "completed"
    assert result["current_node"] == "synthesizer"
    assert len(result["plan"]) == 2
    assert len(result["worker_findings"]) == 2
    assert result["critic_report"]["passed"] is True
    assert result["answer"] == "最终研报：两项证据相互印证。"
    assert len(result["sources"]) == 1
    assert result["trace_id"].startswith("tr_")
    assert len(llm.calls) == 2  # Planner 与 Synthesizer，Critic 为确定性核验
    persisted = workflow.get_state(result["run_id"])
    assert persisted is not None and persisted["status"] == "completed"


@pytest.mark.asyncio
async def test_m9_workers_execute_in_true_parallel(tmp_path: Path):
    async def slow(args: Dict[str, Any]) -> Dict[str, Any]:
        await asyncio.sleep(0.15)
        return {"ok": True, "text": f"done {args['value']}"}

    workflow = DeepResearchWorkflow(
        _StubLLM([_plan("slow", 3)]),  # type: ignore[arg-type]
        _registry(slow, "slow"),
        SQLiteCheckpointer(tmp_path / "parallel.db"),
    )
    started = time.perf_counter()
    result = await workflow.start("验证并行", require_approval=False)
    elapsed = time.perf_counter() - started

    assert result["status"] == "completed"
    assert len(result["worker_findings"]) == 3
    assert elapsed < 0.36, f"三个 150ms 任务疑似串行，总耗时 {elapsed:.3f}s"


@pytest.mark.asyncio
async def test_m9_critic_retries_at_most_once(tmp_path: Path):
    calls = 0

    async def always_missing(args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"ok": False, "error": "证据不足"}

    workflow = DeepResearchWorkflow(
        _StubLLM([_plan("missing")]),  # type: ignore[arg-type]
        _registry(always_missing, "missing"),
        SQLiteCheckpointer(tmp_path / "retry.db"),
        max_critic_retries=1,
    )
    result = await workflow.start("验证防死循环", require_approval=False)

    assert result["status"] == "completed"
    assert calls == 4  # 两个原始任务 + 两个补充任务，严格只重查一轮
    assert result["critic_report"]["retry_count"] == 1
    assert result["critic_report"]["passed"] is False
    assert result["critic_report"]["will_retry"] is False
    assert len(result["worker_findings"]) == 4
    assert len(result["critic_report"]["supplemental_queries"]) == 2


@pytest.mark.asyncio
async def test_m9_restart_from_sqlite_then_approve(tmp_path: Path):
    async def echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "text": "可恢复证据"}

    db_path = tmp_path / "restart.db"
    registry = _registry(echo)
    first = DeepResearchWorkflow(
        _StubLLM([_plan("echo")]), registry, SQLiteCheckpointer(db_path)  # type: ignore[arg-type]
    )
    paused = await first.start("重启后批准", require_approval=True)
    assert paused["status"] == "waiting_approval"
    assert paused["current_node"] == "approval_gate"
    assert paused["interrupt"]["type"] == "research_approval"
    run_id = paused["run_id"]
    first.checkpointer.close()
    del first

    # 新连接 + 新 Workflow 实例模拟进程重启，仅从 run_id 恢复。
    restarted = DeepResearchWorkflow(
        _StubLLM(["批准后的最终报告。"]), registry, SQLiteCheckpointer(db_path)  # type: ignore[arg-type]
    )
    restored = restarted.get_state(run_id)
    assert restored is not None and restored["status"] == "waiting_approval"
    result = await restarted.resume(run_id, approved=True, feedback="请精炼结论")
    assert result["status"] == "completed"
    assert result["answer"] == "批准后的最终报告。"
    assert "请精炼结论" in restarted.llm_client.calls[-1][-1]["content"]
    restarted.checkpointer.close()


@pytest.mark.asyncio
async def test_m9_restart_then_cancel_cleanly(tmp_path: Path):
    async def echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "text": "待审批证据"}

    db_path = tmp_path / "cancel.db"
    first = DeepResearchWorkflow(
        _StubLLM([_plan("echo")]), _registry(echo), SQLiteCheckpointer(db_path)  # type: ignore[arg-type]
    )
    paused = await first.start("重启后取消", require_approval=True)
    first.checkpointer.close()
    del first

    restarted = DeepResearchWorkflow(
        _StubLLM(), _registry(echo), SQLiteCheckpointer(db_path)  # type: ignore[arg-type]
    )
    result = await restarted.resume(paused["run_id"], approved=False)
    assert result["status"] == "cancelled"
    assert result["current_node"] == "approval_gate"
    assert result["answer"] == ""
    assert restarted.llm_client.calls == []  # 拒绝后不得调用 Synthesizer
    assert restarted.get_state(paused["run_id"])["status"] == "cancelled"
    restarted.checkpointer.close()


@pytest.mark.asyncio
async def test_m9_invalid_run_id_and_terminal_resume_boundaries(tmp_path: Path):
    async def echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "text": "boundary"}

    workflow = DeepResearchWorkflow(
        _StubLLM([_plan("echo")]), _registry(echo), SQLiteCheckpointer(tmp_path / "bounds.db")  # type: ignore[arg-type]
    )
    assert workflow.get_state("") is None
    assert workflow.get_state("run_missing") is None
    with pytest.raises(ValueError):
        await workflow.resume("", approved=True)
    with pytest.raises(KeyError):
        await workflow.resume("run_missing", approved=True)

    completed = await workflow.start("边界", require_approval=False)
    with pytest.raises(RuntimeError):
        await workflow.resume(completed["run_id"], approved=True)
    with pytest.raises(ValueError):
        await workflow.start("   ")
