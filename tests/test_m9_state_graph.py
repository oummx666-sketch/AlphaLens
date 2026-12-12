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


@pytest.mark.asyncio
async def test_m9_node_level_checkpoint_visible_during_run(tmp_path: Path):
    """验证节点级 Checkpoint：在进入 approval_gate 前，运行中即可查到 running 状态与当前节点。"""
    db_path = tmp_path / "midrun.db"
    cp = SQLiteCheckpointer(db_path)
    observed: List[Dict[str, Any]] = []

    async def inspect_tool(args: Dict[str, Any]) -> Dict[str, Any]:
        # 在 workers 节点运行期间直接读取表，确认前序节点已落盘为 running
        with cp.lock:
            rows = cp.conn.execute(
                "SELECT run_id, status, current_node FROM workflow_checkpoints"
            ).fetchall()
        observed.extend(dict(r) for r in rows)
        return {"ok": True, "text": f"mid {args.get('value', '')}"}

    workflow = DeepResearchWorkflow(
        _StubLLM([_plan("inspect", 2)]), _registry(inspect_tool, "inspect"), cp  # type: ignore[arg-type]
    )
    result = await workflow.start("验证运行中节点持久化", require_approval=False)
    cp.close()

    assert result["status"] == "completed"
    assert observed, "workers 执行期间未观察到任何运行中 checkpoint 记录"
    assert any(r["status"] == "running" and r["current_node"] == "workers" for r in observed)


@pytest.mark.asyncio
async def test_m9_concurrent_resume_atomic_guard(tmp_path: Path):
    """验证并发双击批准原子防重入：同一 run_id 并发 resume 仅允许 1 个成功，Synthesizer 只调用 1 次。"""

    class _SlowSynthLLM:
        def __init__(self) -> None:
            self.synth_calls = 0

        async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
            sys_msg = messages[0].get("content", "")
            if "研究规划器" in sys_msg:
                return LLMResponse(content=_plan("echo", 2))
            self.synth_calls += 1
            await asyncio.sleep(0.08)
            return LLMResponse(content="唯一一次合成的研报：数据 42。")

    async def echo(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "text": "证据 42"}

    llm = _SlowSynthLLM()
    cp = SQLiteCheckpointer(tmp_path / "race.db")
    workflow = DeepResearchWorkflow(llm, _registry(echo), cp)  # type: ignore[arg-type]
    paused = await workflow.start("测试并发防重入", require_approval=True)
    run_id = paused["run_id"]

    outcomes = await asyncio.gather(
        workflow.resume(run_id, approved=True, feedback="A"),
        workflow.resume(run_id, approved=True, feedback="B"),
        return_exceptions=True,
    )
    cp.close()

    successes = [o for o in outcomes if isinstance(o, dict)]
    errors = [o for o in outcomes if isinstance(o, RuntimeError)]
    assert len(successes) == 1
    assert len(errors) == 1
    assert successes[0]["status"] == "completed"
    assert llm.synth_calls == 1, f"Synthesizer 被重复调用了 {llm.synth_calls} 次"


@pytest.mark.asyncio
async def test_m9_critic_detects_empty_retrieval_and_does_not_self_ground(tmp_path: Path):
    """验证 Critic 识别 ok=True 但空检索的假阳性并打回重查，且不做工具自证假 grounding。"""
    attempts = 0

    async def empty_then_hit(args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            return {"ok": True, "snippets": [], "total": 0}
        return {"ok": True, "snippets": [{"text": "命中有效证据 88.5亿元"}], "total": 1}

    cp = SQLiteCheckpointer(tmp_path / "empty_critic.db")
    workflow = DeepResearchWorkflow(
        _StubLLM([_plan("rag_like", 2), "最终研报：命中有效证据 88.5亿元。"]),  # type: ignore[arg-type]
        _registry(empty_then_hit, "rag_like"),
        cp,
        max_critic_retries=1,
    )
    result = await workflow.start("验证空检索打回", require_approval=False)
    cp.close()

    assert result["status"] == "completed"
    assert attempts == 4  # 初查 2 次全空 → Critic 打回补充重查 2 次命中
    assert result["critic_report"]["retry_count"] == 1
    assert result["critic_report"]["passed"] is True
    assert result["critic_report"]["grounding"]["stage"] == "deferred_to_synthesizer"
    assert result["grounding"]["unsupported_rate"] == 0.0
