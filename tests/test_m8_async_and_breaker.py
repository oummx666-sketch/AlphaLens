# -*- coding: utf-8 -*-
"""M8 验收测试：LLM 三态异步熔断器、并发门控、全链路异步解阻塞（事件循环不阻塞）。

覆盖范围：
1. 熔断器 closed → open → half_open → closed 完整状态流转。
2. 4xx 业务错不触发熔断，5xx / 网络错误才计入。
3. 半开探测成功即恢复、失败立即重新打开。
4. 并发信号量确实限制在途调用数。
5. LLMClient 的 chat 与 chat_stream_with_tools 共用同一熔断门，熔断打开时零成本快速失败。
6. API 路由把同步 SQLite/Qdrant 调用下沉线程池后，事件循环不再被卡住。
7. /api/health 与 /api/stats 暴露熔断器快照且对旧字段 100% 向后兼容。
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIStatusError

from src.api.deps import AppContainer
from src.api.server import create_app
from src.core.config import Settings
from src.core.embeddings.base import BaseEmbedder
from src.core.llm import AsyncCircuitBreaker, CircuitOpenError, CircuitState, LLMClient
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class _Clock:
    """可手动推进的单调时钟。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeCompletions:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def create(self, **kwargs: Any) -> Any:
        raise self.exc


class _FakeChat:
    def __init__(self, exc: Exception) -> None:
        self.completions = _FakeCompletions(exc)


class _FakeOpenAI:
    """只用于让 LLMClient 的 create() 抛出指定异常。"""

    def __init__(self, exc: Exception) -> None:
        self.chat = _FakeChat(exc)

    async def close(self) -> None:
        return None


class _DummyEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "dummy-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.8, 0.2, 0.1, 0.0] for _ in texts]


class _StubLLM:
    """无熔断器的桩客户端，用于验证向后兼容分支。"""

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Any:
        raise AssertionError("本用例不应触发 LLM 调用")

    async def close(self) -> None:
        return None


def _api_error(status_code: int) -> APIStatusError:
    request = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return APIStatusError(
        f"upstream status {status_code}", response=response, body={"error": "boom"}
    )


def _build_container(
    tmp_path: Path,
    *,
    llm_client: Any = None,
    sqlite_store: SQLiteStore | None = None,
) -> tuple[AppContainer, SQLiteStore, QdrantVectorStore]:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = sqlite_store or SQLiteStore(tmp_path / "m8.db")
    vector_store = QdrantVectorStore(path=":memory:", vector_dim=4)
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vector_store,
        embedder=_DummyEmbedder(),
        llm_client=llm_client,  # type: ignore[arg-type]
        upload_dir=tmp_path / "uploads",
    )
    return container, store, vector_store


# --------------------------------------------------------------------------- #
# 1. 三态流转
# --------------------------------------------------------------------------- #
async def test_breaker_trips_from_closed_to_open_and_fast_fails():
    breaker = AsyncCircuitBreaker(name="t", failure_threshold=3, recovery_timeout_sec=30.0)

    assert breaker.snapshot()["state"] == CircuitState.CLOSED.value

    for _ in range(3):
        permit = await breaker.acquire()
        breaker.record_failure(permit, ConnectionError("network down"))
        breaker.release(permit)

    snap = breaker.snapshot()
    assert snap["state"] == CircuitState.OPEN.value
    assert snap["consecutive_failures"] == 3
    assert snap["total_failures"] == 3
    assert snap["retry_after_sec"] > 0

    # 打开后立即快速失败，且不再消耗真实调用
    with pytest.raises(CircuitOpenError) as err:
        await breaker.acquire()
    assert "熔断器" in str(err.value)
    assert breaker.snapshot()["rejected_calls"] == 1


async def test_breaker_success_resets_consecutive_failures():
    breaker = AsyncCircuitBreaker(failure_threshold=3)
    for _ in range(2):
        permit = await breaker.acquire()
        breaker.record_failure(permit, TimeoutError("slow"))
        breaker.release(permit)
    assert breaker.snapshot()["consecutive_failures"] == 2

    permit = await breaker.acquire()
    breaker.record_success(permit)
    breaker.release(permit)
    snap = breaker.snapshot()
    assert snap["state"] == CircuitState.CLOSED.value
    assert snap["consecutive_failures"] == 0
    assert snap["total_successes"] == 1


# --------------------------------------------------------------------------- #
# 2. 4xx 不熔断 / 5xx 熔断
# --------------------------------------------------------------------------- #
async def test_breaker_half_open_recovers_after_recovery_timeout():
    clock = _Clock()
    breaker = AsyncCircuitBreaker(
        failure_threshold=2, recovery_timeout_sec=10.0, clock=clock
    )
    for _ in range(2):
        permit = await breaker.acquire()
        breaker.record_failure(permit, ConnectionError("boom"))
        breaker.release(permit)
    assert breaker.snapshot()["state"] == CircuitState.OPEN.value

    # 冷却期未满：仍然拒绝
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()

    clock.advance(10.5)
    assert breaker.snapshot()["state"] == CircuitState.HALF_OPEN.value

    permit = await breaker.acquire()
    assert permit.half_open is True
    breaker.record_success(permit)
    breaker.release(permit)

    snap = breaker.snapshot()
    assert snap["state"] == CircuitState.CLOSED.value
    assert snap["consecutive_failures"] == 0


async def test_breaker_half_open_failure_reopens_and_limits_probes():
    clock = _Clock()
    breaker = AsyncCircuitBreaker(
        failure_threshold=1,
        recovery_timeout_sec=5.0,
        half_open_max_calls=1,
        clock=clock,
    )
    permit = await breaker.acquire()
    breaker.record_failure(permit, ConnectionError("boom"))
    breaker.release(permit)
    assert breaker.snapshot()["state"] == CircuitState.OPEN.value

    clock.advance(5.1)
    assert breaker.snapshot()["state"] == CircuitState.HALF_OPEN.value

    probe = await breaker.acquire()
    assert probe.half_open is True
    # 半开探测名额已用满，第二个请求必须被拒绝
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()

    # 探测失败立即重新打开
    breaker.record_failure(probe, ConnectionError("still down"))
    breaker.release(probe)
    assert breaker.snapshot()["state"] == CircuitState.OPEN.value


async def test_half_open_business_error_releases_probe_slot():
    """半开探测遇到 4xx 业务错时：不重新打开，且归还探测名额，避免半开饿死。"""
    clock = _Clock()
    breaker = AsyncCircuitBreaker(
        failure_threshold=1,
        recovery_timeout_sec=5.0,
        half_open_max_calls=1,
        clock=clock,
        failure_predicate=lambda exc: not isinstance(exc, ValueError),
    )
    permit = await breaker.acquire()
    breaker.record_failure(permit, ConnectionError("boom"))
    breaker.release(permit)

    clock.advance(5.1)
    probe = await breaker.acquire()
    breaker.record_failure(probe, ValueError("400 bad request"))
    breaker.release(probe)
    assert breaker.snapshot()["state"] == CircuitState.HALF_OPEN.value

    probe2 = await breaker.acquire()
    assert probe2.half_open is True
    breaker.record_success(probe2)
    breaker.release(probe2)
    assert breaker.snapshot()["state"] == CircuitState.CLOSED.value


async def test_llm_client_ignores_4xx_but_trips_on_5xx():
    client_400 = LLMClient(
        api_key="k",
        client=_FakeOpenAI(_api_error(400)),  # type: ignore[arg-type]
        max_retries=1,
        circuit_failure_threshold=2,
    )
    for _ in range(5):
        with pytest.raises(APIStatusError):
            await client_400.chat([{"role": "user", "content": "hi"}])
    snap_400 = client_400.circuit_breaker_snapshot()
    assert snap_400["state"] == CircuitState.CLOSED.value
    assert snap_400["total_failures"] == 0

    client_500 = LLMClient(
        api_key="k",
        client=_FakeOpenAI(_api_error(503)),  # type: ignore[arg-type]
        max_retries=1,
        circuit_failure_threshold=2,
    )
    for _ in range(2):
        with pytest.raises(APIStatusError):
            await client_500.chat([{"role": "user", "content": "hi"}])
    assert client_500.circuit_breaker_snapshot()["state"] == CircuitState.OPEN.value

    # 熔断打开后：chat 与流式入口都在建立连接前快速失败
    with pytest.raises(CircuitOpenError):
        await client_500.chat([{"role": "user", "content": "hi"}])
    stream = client_500.chat_stream_with_tools([{"role": "user", "content": "hi"}])
    with pytest.raises(CircuitOpenError):
        await anext(stream)


# --------------------------------------------------------------------------- #
# 3. 并发门控
# --------------------------------------------------------------------------- #
async def test_breaker_semaphore_caps_in_flight_calls():
    breaker = AsyncCircuitBreaker(failure_threshold=99, max_concurrency=2)
    in_flight = 0
    peak = 0

    async def _call() -> None:
        nonlocal in_flight, peak
        permit = await breaker.acquire()
        try:
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.02)
        finally:
            in_flight -= 1
            breaker.release(permit)
            breaker.record_success(permit)

    await asyncio.gather(*[asyncio.create_task(_call()) for _ in range(8)])
    assert peak <= 2
    assert breaker.snapshot()["total_calls"] == 8


async def test_container_exposes_io_and_llm_semaphores(tmp_path: Path):
    container, store, vector_store = _build_container(tmp_path)
    try:
        assert isinstance(container.io_semaphore, asyncio.Semaphore)
        assert isinstance(container.chat_semaphore, asyncio.Semaphore)
        assert container.max_io_concurrency == 32
        assert container.max_llm_concurrency == 8
        # LLMClient 的熔断门与容器共用同一个并发上限
        assert container.llm_client.circuit_breaker_snapshot()["max_concurrency"] == 8
    finally:
        vector_store.close()
        store.close()


# --------------------------------------------------------------------------- #
# 4. 全链路异步解阻塞：事件循环不被同步 I/O 卡住
# --------------------------------------------------------------------------- #
class _SlowStore(SQLiteStore):
    """在每个同步读方法前注入 40ms 阻塞，模拟真实磁盘/DB 往返。"""

    delay_sec = 0.04

    def _block(self) -> None:
        time.sleep(self.delay_sec)

    def get_stats(self) -> Dict[str, Any]:
        self._block()
        return super().get_stats()

    def list_documents(self, **kwargs: Any) -> List[Dict[str, Any]]:
        self._block()
        return super().list_documents(**kwargs)


async def test_async_routes_do_not_block_event_loop(tmp_path: Path):
    store = _SlowStore(tmp_path / "slow.db")
    container, _, vector_store = _build_container(tmp_path, sqlite_store=store)
    app = create_app(container=container)

    gaps: List[float] = []
    stop = asyncio.Event()

    async def _heartbeat() -> None:
        loop = asyncio.get_running_loop()
        while not stop.is_set():
            t0 = loop.time()
            await asyncio.sleep(0.005)
            gaps.append(((loop.time() - t0) - 0.005) * 1000.0)

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://t.local", timeout=60.0
        ) as client:
            beat = asyncio.create_task(_heartbeat())
            responses = await asyncio.gather(
                *[client.get("/api/health") for _ in range(8)]
            )
            stop.set()
            await beat
    finally:
        vector_store.close()
        store.close()

    assert all(r.status_code == 200 for r in responses)
    # 8 个请求 × 2 次 40ms 同步调用 = 640ms 串行阻塞；若仍阻塞事件循环，
    # 心跳会出现 ≥ 数百毫秒的空洞。下沉线程池后单次空洞应远小于 100ms。
    assert gaps, "心跳采样缺失，事件循环可能完全被卡死"
    assert max(gaps) < 100.0, f"事件循环被同步 I/O 阻塞: 最大空洞 {max(gaps):.1f}ms"


# --------------------------------------------------------------------------- #
# 5. 健康检查与统计接口的熔断器快照 + 向后兼容
# --------------------------------------------------------------------------- #
def test_health_and_stats_expose_breaker_snapshot_without_breaking_old_fields(
    tmp_path: Path,
):
    container, store, vector_store = _build_container(tmp_path)
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            body = health.json()
            # 旧字段一个不少
            for key in (
                "status",
                "app",
                "llm_model",
                "embedding_provider",
                "embedding_model",
                "documents",
                "searchable_chunks",
                "qdrant_points",
                "plugins",
            ):
                assert key in body, f"健康检查丢失旧字段: {key}"
            breaker = body["llm_circuit_breaker"]
            assert breaker["state"] == CircuitState.CLOSED.value
            assert breaker["enabled"] is True
            assert breaker["failure_threshold"] == 5

            stats = client.get("/api/stats")
            assert stats.status_code == 200
            stats_body = stats.json()
            for key in (
                "documents",
                "total_chunks",
                "searchable_chunks",
                "qdrant_points",
                "sessions",
                "traces_total",
                "avg_latency_ms",
                "p95_latency_ms",
                "total_tokens",
                "est_cost_cny",
                "llm_model",
            ):
                assert key in stats_body, f"统计接口丢失旧字段: {key}"
            assert stats_body["llm_circuit_breaker"]["name"] == "llm"
    finally:
        vector_store.close()
        store.close()


def test_health_reports_disabled_snapshot_for_client_without_breaker(tmp_path: Path):
    container, store, vector_store = _build_container(tmp_path, llm_client=_StubLLM())
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            body = client.get("/api/health").json()
            assert body["status"] == "ok"
            assert body["llm_circuit_breaker"]["state"] == "disabled"
            assert body["llm_circuit_breaker"]["enabled"] is False
    finally:
        vector_store.close()
        store.close()
