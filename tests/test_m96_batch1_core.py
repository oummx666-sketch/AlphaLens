# -*- coding: utf-8 -*-
"""M9.6 Batch 1：熔断器代次/取消安全与 Grounding 真值回归。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.core.agent.grounding import (
    extract_evidence_texts_from_tool_result,
    extract_salient_numbers,
    verify_answer_grounding,
)
from src.core.llm import AsyncCircuitBreaker, CircuitOpenError, CircuitState, LLMClient


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _chunk(content: str = "", finish: bool = False) -> Any:
    return SimpleNamespace(
        model="stub",
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop" if finish else None,
                delta=SimpleNamespace(content=content or None, tool_calls=None),
            )
        ],
    )


class _StreamingCompletions:
    def __init__(self) -> None:
        self.blocking = True
        self.calls = 0
        self.first_seen = asyncio.Event()

    async def create(self, **kwargs: Any) -> Any:
        self.calls += 1

        async def stream() -> Any:
            yield _chunk("partial")
            self.first_seen.set()
            if self.blocking:
                await asyncio.Event().wait()
            yield _chunk(finish=True)

        return stream()


class _StreamingOpenAI:
    def __init__(self) -> None:
        self.completions = _StreamingCompletions()
        self.chat = SimpleNamespace(completions=self.completions)

    async def close(self) -> None:
        return None


def _half_open_client() -> tuple[LLMClient, _StreamingOpenAI, _Clock]:
    clock = _Clock()
    breaker = AsyncCircuitBreaker(
        failure_threshold=1,
        recovery_timeout_sec=5.0,
        half_open_max_calls=1,
        clock=clock,
    )
    fake = _StreamingOpenAI()
    client = LLMClient(api_key="k", client=fake, circuit_breaker=breaker, max_retries=1)  # type: ignore[arg-type]
    return client, fake, clock


async def _trip_to_half_open(client: LLMClient, clock: _Clock) -> None:
    breaker = client.circuit_breaker
    permit = await breaker.acquire()
    breaker.record_failure(permit, ConnectionError("trip"))
    breaker.release(permit)
    assert breaker.state is CircuitState.OPEN
    clock.advance(5.1)
    assert breaker.state is CircuitState.HALF_OPEN


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["aclose", "cancel"])
async def test_m96_half_open_stream_interruption_releases_probe(mode: str):
    client, fake, clock = _half_open_client()
    await _trip_to_half_open(client, clock)
    failures_before = client.circuit_breaker_snapshot()["total_failures"]

    if mode == "aclose":
        stream = client.chat_stream_with_tools([{"role": "user", "content": "hi"}])
        first = await anext(stream)
        assert first["type"] == "content"
        await stream.aclose()
    else:
        events: List[Dict[str, Any]] = []

        async def consume() -> None:
            async for event in client.chat_stream_with_tools([{"role": "user", "content": "hi"}]):
                events.append(event)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(fake.completions.first_seen.wait(), timeout=1.0)
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events and events[0]["type"] == "content"

    snapshot = client.circuit_breaker_snapshot()
    assert snapshot["state"] == "half_open"
    assert snapshot["half_open_granted"] == 0
    assert snapshot["half_open_in_flight"] == 0
    assert snapshot["total_failures"] == failures_before

    # 中断后的下一次探测可以真实成功并恢复 CLOSED。
    fake.completions.blocking = False
    completed = [
        event
        async for event in client.chat_stream_with_tools([{"role": "user", "content": "next"}])
    ]
    assert completed[-1]["type"] == "done"
    assert client.circuit_breaker_snapshot()["state"] == "closed"


@pytest.mark.asyncio
async def test_m96_queued_waiter_rechecks_open_after_semaphore():
    clock = _Clock()
    breaker = AsyncCircuitBreaker(
        failure_threshold=1,
        recovery_timeout_sec=30.0,
        max_concurrency=1,
        clock=clock,
    )
    first = await breaker.acquire()
    waiter = asyncio.create_task(breaker.acquire())
    await asyncio.sleep(0)
    assert not waiter.done()

    breaker.record_failure(first, ConnectionError("trip while waiter queued"))
    breaker.release(first)
    with pytest.raises(CircuitOpenError):
        await waiter
    snapshot = breaker.snapshot()
    assert snapshot["state"] == "open"
    assert snapshot["total_calls"] == 1  # 过期等待者未获发真实出站凭证
    assert snapshot["rejected_calls"] == 1


@pytest.mark.asyncio
async def test_m96_stale_permit_cannot_close_new_half_open_generation():
    clock = _Clock()
    breaker = AsyncCircuitBreaker(
        failure_threshold=1, recovery_timeout_sec=5.0, clock=clock
    )
    stale = await breaker.acquire()
    failing = await breaker.acquire()
    breaker.record_failure(failing, ConnectionError("trip"))
    breaker.release(failing)
    clock.advance(5.1)
    probe = await breaker.acquire()
    assert probe.half_open and probe.generation != stale.generation

    breaker.record_success(stale)
    breaker.release(stale)
    snapshot = breaker.snapshot()
    assert snapshot["state"] == "half_open"
    assert snapshot["total_successes"] == 0

    breaker.record_success(probe)
    breaker.record_success(probe)  # 恰好结算一次
    breaker.release(probe)
    breaker.release(probe)
    final = breaker.snapshot()
    assert final["state"] == "closed"
    assert final["total_successes"] == 1
    assert final["half_open_in_flight"] == 0


def test_m96_tool_evidence_extractor_removes_metadata_and_failures():
    raw = {
        "ok": True,
        "query": "123.45亿元",
        "sql": "SELECT 999.99",
        "count": 0,
        "total": 0,
        "columns": ["revenue"],
        "snippets": [],
        "rows": [{"revenue": 10000.0}],
        "result": 7.5,
        "nested": {"text": "真实正文 20.5 亿元"},
        "_internal": "888.88 亿元",
    }
    evidence = extract_evidence_texts_from_tool_result(raw)
    joined = "\n".join(evidence)
    assert "10000.0" in joined and "7.5" in joined and "真实正文 20.5 亿元" in joined
    for polluted in ("123.45", "999.99", "888.88", "SELECT"):
        assert polluted not in joined
    assert extract_evidence_texts_from_tool_result({"ok": False, "result": 100}) == []


def test_m96_grounding_rejects_empty_zero_cross_unit_and_positive_profit():
    empty = extract_evidence_texts_from_tool_result(
        {"ok": True, "query": "123.45 亿元", "count": 0, "snippets": []}
    )
    assert empty == []
    assert verify_answer_grounding("营业收入 123.45 亿元。", empty).unsupported_rate == 1.0
    # 即使调用方尚未接入提取器，零值严格分离也能挡住换算趋零误配。
    assert verify_answer_grounding("营业收入 123.45 亿元。", ["count=0"]).unsupported_rate == 1.0
    assert verify_answer_grounding("增速对应 7.5 亿元。", ["增速 7.5%"]).unsupported_rate == 1.0
    assert verify_answer_grounding("净利润亏损 100 亿元。", ["净利润盈利 100 亿元"]).unsupported_rate == 1.0


def test_m96_grounding_allows_real_equivalent_units_and_ratio_decimal():
    report = verify_answer_grounding(
        "营业收入 1 亿元，净利润亏损 100 万元，利润率 7.5%。",
        ["营业收入 10000 万元", "净利润 -100 万元", "margin=0.075"],
    )
    assert report.total_numbers == 3
    assert report.unsupported_numbers == []


def test_m96_line_decimal_and_six_digit_money_are_not_truncated():
    answer = "12.34亿元\n123456.78亿元\n本期现金余额 123456元。"
    assert extract_salient_numbers(answer) == [
        ("12.34亿元", 12.34),
        ("123456.78亿元", 123456.78),
        ("123456元", 123456.0),
    ]
    # P2-6：行首 6 位整数加小数金额在空证据下必须完整保留，不得被截成 78亿元
    empty_report = verify_answer_grounding("123456.78亿元", [])
    assert empty_report.unsupported_numbers == ["123456.78亿元"]
    report = verify_answer_grounding(answer, ["12.34亿元", "123456.78亿元", "123456元"])
    assert report.grounded_numbers == 3
    assert report.unsupported_numbers == []


@pytest.mark.asyncio
async def test_m96_outer_chat_stream_aclose_releases_half_open_immediately():
    """P0 包装层即时释放：外层 chat_stream.aclose() 同一 tick 归还探测名额，无需额外调度延迟。"""
    client, fake, clock = _half_open_client()
    await _trip_to_half_open(client, clock)

    stream = client.chat_stream([{"role": "user", "content": "hi"}])
    first = await anext(stream)
    assert first == "partial"
    await stream.aclose()

    # 不做任何额外 asyncio.sleep(0)，立刻断言探测名额已释放并可直接发起下一轮探测
    snap = client.circuit_breaker_snapshot()
    assert snap["state"] == "half_open"
    assert snap["half_open_granted"] == 0
    assert snap["half_open_in_flight"] == 0

    fake.completions.blocking = False
    chunks = [c async for c in client.chat_stream([{"role": "user", "content": "probe"}])]
    assert chunks == ["partial"]
    assert client.circuit_breaker_snapshot()["state"] == "closed"


def test_m96_grounding_strict_units_and_structured_tool_evidence():
    """P1-3 + P2-4：屏蔽检索 rank/page/score、SQL row_count、计算器 expression；保留 SQL 业务列与严格货币量纲。"""
    # 1. 真实 rag_search 返回包：正文只有 abc，但含 rank=1 / page=3 / score=0.0123
    rag_res = {
        "ok": True,
        "query": "123.45亿元",
        "count": 1,
        "snippets": [
            {
                "rank": 1,
                "doc_id": "doc_1",
                "source": "demo.pdf",
                "page": 3,
                "chunk_type": "text",
                "score": 0.0123,
                "text": "abc",
            }
        ],
    }
    rag_ev = extract_evidence_texts_from_tool_result(rag_res)
    assert rag_ev == ["abc"]
    assert verify_answer_grounding("营业收入 123.45 亿元。", rag_ev).unsupported_rate == 1.0

    # 2. 显式货币单位严格换算：1元 不能支撑 1亿元，1亿元 也不能支撑 1元，但 10000万元 支撑 1亿元
    assert verify_answer_grounding("营收 1 亿元。", ["手续费 1 元"]).unsupported_rate == 1.0
    assert verify_answer_grounding("手续费 1 元。", ["营收 1 亿元"]).unsupported_rate == 1.0
    assert verify_answer_grounding("营收 1 亿元。", ["营收 10000 万元"]).unsupported_rate == 0.0

    # 3. SQL 真实包：屏蔽 row_count/sql，保留名为 total/count 的真实业务列并绑定 unit
    sql_res = {
        "ok": True,
        "sql": "SELECT 999.99 AS fake",
        "columns": ["total", "count", "unit"],
        "row_count": 77,
        "truncated": False,
        "rows": [{"total": 520.5, "count": 12.5, "unit": "亿元"}],
    }
    sql_ev = extract_evidence_texts_from_tool_result(sql_res)
    assert verify_answer_grounding("合计 520.5 亿元，分项 12.5 亿元。", sql_ev).unsupported_rate == 0.0
    assert verify_answer_grounding("合计 77.0 亿元。", sql_ev).unsupported_rate == 1.0
    assert verify_answer_grounding("合计 999.99 亿元。", sql_ev).unsupported_rate == 1.0

    # 4. 计算器真实包：屏蔽输入 expression，只保留 result/raw_result
    calc_res = {"ok": True, "expression": "888.88 + 111.12", "result": 1000.0, "raw_result": 1000.0}
    calc_ev = extract_evidence_texts_from_tool_result(calc_res)
    assert verify_answer_grounding("结果为 1000.00 万元。", calc_ev).unsupported_rate == 0.0
    assert verify_answer_grounding("原数为 888.88 万元。", calc_ev).unsupported_rate == 1.0

    # 5. SQL 行数值为数字字符串（如 "1"）且带 unit="元" 时必须绑定单位，绝不能支撑 1亿元
    sql_str_num = {
        "ok": True,
        "sql": "SELECT '1' AS total, '元' AS unit",
        "columns": ["total", "unit"],
        "row_count": 1,
        "rows": [{"total": "1", "unit": "元"}],
    }
    sql_str_ev = extract_evidence_texts_from_tool_result(sql_str_num)
    assert "1元" in sql_str_ev
    assert verify_answer_grounding("营收 1 亿元。", sql_str_ev).unsupported_rate == 1.0
    assert verify_answer_grounding("手续费 1 元。", sql_str_ev).unsupported_rate == 0.0


def test_m96_truncated_tool_payload_hides_tail_numbers_from_grounding():
    """P1-3 裁剪同源：长文本截断与单个超长字段裁剪/preview 兜底均不得把尾部数字或 SQL 回显金额当证据。"""
    import json
    from src.core.agent.loop import _build_tool_message_payload

    long_text = ("A" * 2000) + " 被截断的隐藏营收 9876.54 亿元"
    raw_res = {
        "ok": True,
        "count": 12,
        "snippets": [
            {"rank": i, "page": i, "score": 0.9, "text": long_text}
            for i in range(1, 13)
        ],
    }
    payload_str = _build_tool_message_payload(raw_res, max_chars=4000)
    shown = json.loads(payload_str)
    shown.setdefault("ok", True)
    shown_ev = extract_evidence_texts_from_tool_result(shown)
    assert "9876.54" not in "\n".join(shown_ev)
    assert verify_answer_grounding("营业收入 9876.54 亿元。", shown_ev).unsupported_rate == 1.0

    # 单个超长 SQL 字段触发结构化字符串裁剪时保留结构且屏蔽 sql 回显金额
    giant_sql_res = {
        "ok": True,
        "sql": "SELECT 7654.32 AS echoed_money",
        "columns": ["note", "total", "unit"],
        "row_count": 1,
        "rows": [{"note": "X" * 25000, "total": "1", "unit": "元"}],
    }
    sql_payload = json.loads(_build_tool_message_payload(giant_sql_res, max_chars=1200))
    sql_ev = extract_evidence_texts_from_tool_result(sql_payload)
    assert verify_answer_grounding("金额 7654.32 亿元。", sql_ev).unsupported_rate == 1.0
    assert verify_answer_grounding("营收 1 亿元。", sql_ev).unsupported_rate == 1.0

    # 极端兜底触发 preview 字段时，preview 也不得将原始 sql 回显当证据
    preview_fallback = {
        "ok": True,
        "_truncated": True,
        "preview": '{"sql": "SELECT 7654.32", "rows": []}',
    }
    assert extract_evidence_texts_from_tool_result(preview_fallback) == []
