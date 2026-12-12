# -*- coding: utf-8 -*-
"""标准三态异步熔断器（closed → open → half_open）。

设计目标：
1. 纯标准库实现，零第三方依赖、零领域耦合，可被任意异步客户端复用。
2. 只把「基础设施类失败」计入熔断：网络异常、超时、5xx、429；4xx 业务错一律不计，
   避免一次参数写错就把整条 LLM 链路熔断。
3. 熔断打开时立即抛 `CircuitOpenError` 快速失败，不占用线程、不产生额外计费。
4. 内置 `asyncio.Semaphore` 并发闸门，防止熔断恢复瞬间被流量打穿。
5. `snapshot()` 输出可直接 JSON 序列化的状态快照，供 /api/health 与 /api/stats 观测。
"""
from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Dict, Optional


class CircuitState(str, Enum):
    """熔断器三态。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """熔断器打开时的快速失败异常（不属于可重试的网络错误）。"""

    def __init__(self, name: str, retry_after_sec: float, detail: str = "") -> None:
        self.name = name
        self.retry_after_sec = round(max(0.0, retry_after_sec), 3)
        message = (
            f"熔断器 '{name}' 已打开，请求被快速拒绝；"
            f"约 {self.retry_after_sec:.1f}s 后进入半开探测。"
        )
        if detail:
            message = f"{message} {detail}"
        super().__init__(message)


def _default_failure_predicate(exc: BaseException) -> bool:
    """默认只把真实异常视为失败，熔断器自身的拒绝与控制流异常不计。"""
    return not isinstance(exc, (CircuitOpenError, asyncio.CancelledError))


@dataclass
class _Permit:
    """一次调用的放行凭证，用于把「成功/失败」精确归账到对应状态。"""

    half_open: bool = False
    settled: bool = False


@dataclass
class AsyncCircuitBreaker:
    """三态异步熔断门。

    参数：
        name: 熔断器名称，出现在异常与快照中。
        failure_threshold: closed 态下连续失败多少次后打开（默认 5）。
        recovery_timeout_sec: open 态冷却时长，超时后转 half_open 放行探测（默认 30s）。
        half_open_max_calls: half_open 态同时允许的最大探测调用数（默认 1）。
        max_concurrency: 并发闸门，限制同时在途调用数（默认 8）。
        failure_predicate: 判定「该异常是否计入熔断」的谓词，默认排除 CircuitOpenError。
        clock: 单调时钟，便于测试注入。
    """

    name: str = "llm"
    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0
    half_open_max_calls: int = 1
    max_concurrency: int = 8
    failure_predicate: Callable[[BaseException], bool] = _default_failure_predicate
    clock: Callable[[], float] = time.monotonic

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _consecutive_failures: int = field(default=0, init=False)
    _half_open_granted: int = field(default=0, init=False)
    _half_open_in_flight: int = field(default=0, init=False)
    _opened_at: Optional[float] = field(default=None, init=False)
    _state_changed_at: float = field(default=0.0, init=False)
    _total_calls: int = field(default=0, init=False)
    _total_successes: int = field(default=0, init=False)
    _total_failures: int = field(default=0, init=False)
    _rejected_calls: int = field(default=0, init=False)
    _last_failure: str = field(default="", init=False)
    _lock: Any = field(default=None, init=False, repr=False)
    _semaphore: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # 状态迁移不加锁会让并发探测互相覆盖，这里用最轻量的互斥锁保护纯内存临界区
        self._lock = threading.Lock()
        self.failure_threshold = max(1, int(self.failure_threshold))
        self.recovery_timeout_sec = max(0.0, float(self.recovery_timeout_sec))
        self.half_open_max_calls = max(1, int(self.half_open_max_calls))
        self.max_concurrency = max(1, int(self.max_concurrency))
        self._state_changed_at = self.clock()
        self._semaphore = asyncio.Semaphore(self.max_concurrency)

    # ---------------- 内部状态机 ----------------
    def _remaining_open_sec_locked(self) -> float:
        if self._opened_at is None:
            return 0.0
        elapsed = self.clock() - self._opened_at
        return max(0.0, self.recovery_timeout_sec - elapsed)

    def _enter_open_locked(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self.clock()
        self._state_changed_at = self._opened_at
        self._half_open_granted = 0
        self._half_open_in_flight = 0

    def _enter_half_open_locked(self) -> None:
        self._state = CircuitState.HALF_OPEN
        self._state_changed_at = self.clock()
        self._half_open_granted = 0
        self._half_open_in_flight = 0

    def _enter_closed_locked(self) -> None:
        self._state = CircuitState.CLOSED
        self._state_changed_at = self.clock()
        self._consecutive_failures = 0
        self._half_open_granted = 0
        self._half_open_in_flight = 0
        self._opened_at = None

    def _maybe_recover_locked(self) -> None:
        """open 态冷却期满后自动转 half_open。"""
        if self._state is CircuitState.OPEN and self._remaining_open_sec_locked() <= 0.0:
            self._enter_half_open_locked()

    # ---------------- 放行与归账 ----------------
    async def acquire(self) -> _Permit:
        """申请一次调用放行。熔断打开时抛 CircuitOpenError（不占用并发槽）。"""
        with self._lock:
            self._maybe_recover_locked()
            if self._state is CircuitState.OPEN:
                self._rejected_calls += 1
                raise CircuitOpenError(self.name, self._remaining_open_sec_locked())
            permit = _Permit()
            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_granted >= self.half_open_max_calls:
                    self._rejected_calls += 1
                    raise CircuitOpenError(
                        self.name,
                        self.recovery_timeout_sec,
                        detail="半开探测名额已满。",
                    )
                self._half_open_granted += 1
                self._half_open_in_flight += 1
                permit.half_open = True
            self._total_calls += 1

        try:
            await self._semaphore.acquire()
        except BaseException:
            if permit.half_open:
                with self._lock:
                    self._half_open_granted = max(0, self._half_open_granted - 1)
                    self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            raise
        return permit

    def record_success(self, permit: _Permit) -> None:
        if permit.settled:
            return
        permit.settled = True
        with self._lock:
            self._total_successes += 1
            if permit.half_open or self._state is CircuitState.HALF_OPEN:
                # 半开探测成功即完全恢复
                self._enter_closed_locked()
            else:
                self._consecutive_failures = 0

    def record_failure(self, permit: _Permit, exc: BaseException) -> None:
        """登记失败；仅当谓词判定为基础设施故障时才累加并可能打开熔断。"""
        if permit.settled:
            return
        permit.settled = True
        if not self.failure_predicate(exc):
            # 4xx 业务错不计入熔断；但若它占用了半开探测名额，必须归还，否则半开会饿死
            if permit.half_open:
                with self._lock:
                    if self._state is CircuitState.HALF_OPEN:
                        self._half_open_granted = max(0, self._half_open_granted - 1)
            return
        with self._lock:
            self._total_failures += 1
            self._last_failure = f"{type(exc).__name__}: {exc}"[:200]
            if permit.half_open or self._state is CircuitState.HALF_OPEN:
                # 半开探测失败立即重新打开，避免放量涌入
                self._enter_open_locked()
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._enter_open_locked()

    def release(self, permit: _Permit) -> None:
        """归还并发槽（无论成功、失败还是被取消都必须调用）。"""
        if permit.half_open:
            with self._lock:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
        self._semaphore.release()

    @asynccontextmanager
    async def guard(self) -> AsyncIterator[_Permit]:
        """上下文管理器形态：`async with breaker.guard(): ...`。"""
        permit = await self.acquire()
        try:
            yield permit
        except BaseException as exc:
            self.record_failure(permit, exc)
            raise
        else:
            self.record_success(permit)
        finally:
            self.release(permit)

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_recover_locked()
            return self._state

    # ---------------- 可观测性 ----------------
    def snapshot(self) -> Dict[str, Any]:
        """返回可 JSON 序列化的状态快照（供 /api/health 与 /api/stats 暴露）。"""
        with self._lock:
            self._maybe_recover_locked()
            now = self.clock()
            return {
                "name": self.name,
                "state": self._state.value,
                "enabled": True,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout_sec": self.recovery_timeout_sec,
                "half_open_max_calls": self.half_open_max_calls,
                "max_concurrency": self.max_concurrency,
                "consecutive_failures": self._consecutive_failures,
                "total_calls": self._total_calls,
                "total_successes": self._total_successes,
                "total_failures": self._total_failures,
                "rejected_calls": self._rejected_calls,
                "half_open_in_flight": self._half_open_in_flight,
                "retry_after_sec": round(self._remaining_open_sec_locked(), 3)
                if self._state is CircuitState.OPEN
                else 0.0,
                "state_changed_ago_sec": round(max(0.0, now - self._state_changed_at), 3),
                "last_failure": self._last_failure,
            }


def disabled_snapshot(name: str = "llm") -> Dict[str, Any]:
    """未装配熔断器（如测试桩客户端）时返回的占位快照，保证字段结构稳定。"""
    return {
        "name": name,
        "state": "disabled",
        "enabled": False,
        "failure_threshold": 0,
        "recovery_timeout_sec": 0.0,
        "half_open_max_calls": 0,
        "max_concurrency": 0,
        "consecutive_failures": 0,
        "total_calls": 0,
        "total_successes": 0,
        "total_failures": 0,
        "rejected_calls": 0,
        "half_open_in_flight": 0,
        "retry_after_sec": 0.0,
        "state_changed_ago_sec": 0.0,
        "last_failure": "",
    }
