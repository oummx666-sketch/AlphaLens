# -*- coding: utf-8 -*-
import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

import pytest

from src.core.agent import (
    AgentEngine,
    ConversationMemory,
    ToolRegistry,
    ToolSpec,
)
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.storage import SQLiteStore


class _ScriptedLLM:
    """按脚本顺序返回响应的 Mock LLM，用于验证多步并行工具调用、自纠错、改写和防死循环。"""

    def __init__(self, responses: List[LLMResponse], stream_fallback: str = "强制收敛结论") -> None:
        self._responses = list(responses)
        self._stream_fallback = stream_fallback
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if not self._responses:
            return LLMResponse(content="兜底回答", usage=TokenUsage(5, 5, 10))
        return self._responses.pop(0)

    async def chat_stream(self, messages: List[Dict[str, Any]], **kwargs: Any) -> AsyncIterator[str]:
        self.calls.append({"messages": messages, "kwargs": kwargs, "stream": True})
        yield self._stream_fallback


@pytest.mark.asyncio
async def test_agent_parallel_tools_self_correction_and_multi_turn_memory(tmp_path: Path):
    store = SQLiteStore(tmp_path / "agent.db")
    registry = ToolRegistry()
    sql_attempts = {"n": 0}

    async def _mock_sql(args: Dict[str, Any]) -> Dict[str, Any]:
        sql_attempts["n"] += 1
        if "BAD_COL" in args.get("sql", ""):
            return {"ok": False, "error": "no such column: BAD_COL"}
        return {"ok": True, "rows": [{"company_name": "万科A", "revenue_yi": 1049.99, "net_profit_yi": -239.44}]}

    async def _mock_calc(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "result": -22.80}

    async def _mock_rag(args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": True,
            "snippets": [{"source": "贵州茅台 2025A", "page": 3, "text": "宏观消费波动风险"}],
            "_sources": [{"chunk_id": "c1", "source": "贵州茅台 2025A", "page": 3, "chunk_type": "child", "score": 0.9}],
        }

    registry.register_many(
        [
            ToolSpec("query_financial_sql", "sql", {"type": "object"}, _mock_sql),
            ToolSpec("python_calculator", "calc", {"type": "object"}, _mock_calc),
            ToolSpec("rag_search", "rag", {"type": "object"}, _mock_rag),
        ]
    )

    # 第 1 轮对话（首轮无历史不触发改写）：
    # Step 1 故意写错列名 -> Step 2 并行调正确 SQL + RAG + Calc -> Step 3 收敛输出
    # 第 2 轮对话（有历史触发 Query 改写 -> 直接回复）
    llm = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[ToolCallRequest("tc1", "query_financial_sql", json.dumps({"sql": "SELECT BAD_COL FROM t"}))],
                usage=TokenUsage(100, 20, 120),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest("tc2", "query_financial_sql", json.dumps({"sql": "SELECT * FROM financial_metrics"})),
                    ToolCallRequest("tc3", "python_calculator", json.dumps({"expression": "-239.44/1049.99*100"})),
                    ToolCallRequest("tc4", "rag_search", json.dumps({"query": "茅台风险"})),
                ],
                usage=TokenUsage(150, 40, 190),
            ),
            LLMResponse(
                content="万科A亏损 239.44 亿元，净利率 -22.80%；茅台 2025 年报第 3 页提示宏观消费波动风险。",
                usage=TokenUsage(200, 50, 250),
            ),
            # 第 2 轮：先由 rewrite_query 调一次 chat，再由 agent loop 调一次 chat
            LLMResponse(content="万科A 2026Q3 营业收入是多少？", usage=TokenUsage(60, 15, 75)),
            LLMResponse(content="万科A 2026Q3 营收为 1049.99 亿元。", usage=TokenUsage(120, 30, 150)),
        ]
    )

    try:
        memory = ConversationMemory(store, window_turns=4)
        engine = AgentEngine(
            llm_client=llm,  # type: ignore[arg-type]
            tool_registry=registry,
            memory=memory,
            sqlite_store=store,
            max_steps=5,
            enable_query_rewrite=True,
        )

        r1 = await engine.run("哪家亏损？算净利率并查茅台风险", session_id="s_demo", domain="finance")
        assert sql_attempts["n"] == 2
        assert len(r1.tool_steps) == 4
        assert r1.tool_steps[0].ok is False  # 第 1 次 SQL 报错被记录并回传纠错
        assert all(s.ok for s in r1.tool_steps[1:])
        assert len(r1.sources) == 1
        assert r1.usage.total_tokens == 560

        # 第 2 轮追问验证指代消解改写 + 历史消息落盘
        r2 = await engine.run("那它营收多少？", session_id="s_demo", domain="finance")
        assert r2.rewritten_query == "万科A 2026Q3 营业收入是多少？"
        assert "1049.99" in r2.answer

        msgs = store.get_messages("s_demo")
        assert len(msgs) == 4
        traces = store.list_traces()
        assert len(traces) == 2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_agent_max_steps_guard_prevents_infinite_loop(tmp_path: Path):
    store = SQLiteStore(tmp_path / "guard.db")
    registry = ToolRegistry()

    async def _noop(args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "data": "ok"}

    registry.register(ToolSpec("noop", "noop", {"type": "object"}, _noop))

    # 连续两轮都一直要求调工具，max_steps=2 时必须强制进入流式收敛，绝不死循环
    llm = _ScriptedLLM(
        [
            LLMResponse(tool_calls=[ToolCallRequest("t1", "noop", "{}")], usage=TokenUsage(10, 5, 15)),
            LLMResponse(tool_calls=[ToolCallRequest("t2", "noop", "{}")], usage=TokenUsage(10, 5, 15)),
        ],
        stream_fallback="已达到最大步数，基于现有信息给出总结。",
    )
    try:
        engine = AgentEngine(
            llm_client=llm,  # type: ignore[arg-type]
            tool_registry=registry,
            memory=ConversationMemory(store),
            sqlite_store=store,
            max_steps=2,
        )
        res = await engine.run("测试防死循环", session_id="s_guard")
        assert len(res.tool_steps) == 2
        assert "最大步数" in res.answer
    finally:
        store.close()
