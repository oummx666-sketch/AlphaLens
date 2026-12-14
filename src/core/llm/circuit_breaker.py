# -*- coding: utf-8 -*-
"""标准三态异步熔断器（closed → open → half_open），支持代次与取消安全。"""
from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Dict, Optional


class CircuitState(str, Enum):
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
    return not isinstance(exc, (CircuitOpenError, asyncio.CancelledError, GeneratorExit))


@dataclass
class _Permit:
    """一张凭证只属于签发它的状态代次，结算与释放均幂等。"""

    generation: int
    half_open: bool = False
    settled: bool = False
    released: bool = False


@dataclass
class AsyncCircuitBreaker:
    """三态异步熔断门；状态迁移递增代次，隔离旧在途请求的迟到回调。"""

    name: str = "llm"
    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0
    half_open_max_calls: int = 1
    max_concurrency: int = 8
    failure_predicate: Callable[[BaseException], bool] = _default_failure_predicate
    clock: Callable[[], float] = time.monotonic

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _generation: int = field(default=0, init=False)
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
        self._lock = threading.Lock()
        self.failure_threshold = max(1, int(self.failure_threshold))
        self.recovery_timeout_sec = max(0.0, float(self.recovery_timeout_sec))
        self.half_open_max_calls = max(1, int(self.half_open_max_calls))
        self.max_concurrency = max(1, int(self.max_concurrency))
        self._state_changed_at = self.clock()
        self._semaphore = asyncio.Semaphore(self.max_concurrency)

    def _remaining_open_sec_locked(self) -> float:
        if self._opened_at is None:
            return 0.0
        elapsed = self.clock() - self._opened_at
        return max(0.0, self.recovery_timeout_sec - elapsed)

    def _enter_open_locked(self) -> None:
        self._generation += 1
        self._state = CircuitState.OPEN
        self._opened_at = self.clock()
        self._state_changed_at = self._opened_at
        self._half_open_granted = 0
        self._half_open_in_flight = 0

    def _enter_half_open_locked(self) -> None:
        self._generation += 1
        self._state = CircuitState.HALF_OPEN
        self._state_changed_at = self.clock()
        self._half_open_granted = 0
        self._half_open_in_flight = 0

    def _enter_closed_locked(self) -> None:
        self._generation += 1
        self._state = CircuitState.CLOSED
        self._state_changed_at = self.clock()
        self._consecutive_failures = 0
        self._half_open_granted = 0
        self._half_open_in_flight = 0
        self._opened_at = None

    def _maybe_recover_locked(self) -> None:
        if self._state is CircuitState.OPEN and self._remaining_open_sec_locked() <= 0.0:
            self._enter_half_open_locked()

    def _assert_available_locked(self) -> None:
        self._maybe_recover_locked()
        if self._state is CircuitState.OPEN:
            self._rejected_calls += 1
            raise CircuitOpenError(self.name, self._remaining_open_sec_locked())
        if (
            self._state is CircuitState.HALF_OPEN
            and self._half_open_granted >= self.half_open_max_calls
        ):
            self._rejected_calls += 1
            raise CircuitOpenError(
                self.name, self.recovery_timeout_sec, detail="半开探测名额已满。"
            )

    async def acquire(self) -> _Permit:
        """先快速预检再等并发槽；获槽后复验并签发当期凭证。"""
        with self._lock:
            self._assert_available_locked()
        await self._semaphore.acquire()
        try:
            with self._lock:
                # 排队期间可能已由其他请求触发 OPEN；过期等待者不得出站。
                self._assert_available_locked()
                half_open = self._state is CircuitState.HALF_OPEN
                permit = _Permit(generation=self._generation, half_open=half_open)
                if half_open:
                    self._half_open_granted += 1
                    self._half_open_in_flight += 1
                self._total_calls += 1
                return permit
        except BaseException:
            self._semaphore.release()
            raise

    def _is_current_locked(self, permit: _Permit) -> bool:
        return permit.generation == self._generation

    def record_success(self, permit: _Permit) -> None:
        if permit.settled:
            return
        permit.settled = True
        with self._lock:
            if not self._is_current_locked(permit):
                return
            self._total_successes += 1
            if permit.half_open:
                self._enter_closed_locked()
            else:
                self._consecutive_failures = 0

    def record_failure(self, permit: _Permit, exc: BaseException) -> None:
        if permit.settled:
            return
        permit.settled = True
        with self._lock:
            if not self._is_current_locked(permit):
                return
            if not self.failure_predicate(exc):
                if permit.half_open and self._state is CircuitState.HALF_OPEN:
                    self._half_open_granted = max(0, self._half_open_granted - 1)
                return
            self._total_failures += 1
            self._last_failure = f"{type(exc).__name__}: {exc}"[:200]
            if permit.half_open:
                self._enter_open_locked()
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._enter_open_locked()

    def cancel(self, permit: _Permit) -> None:
        """取消/断连不计失败，但必须归还当期半开探测名额。"""
        if permit.settled:
            return
        permit.settled = True
        with self._lock:
            if (
                self._is_current_locked(permit)
                and permit.half_open
                and self._state is CircuitState.HALF_OPEN
            ):
                self._half_open_granted = max(0, self._half_open_granted - 1)

    def release(self, permit: _Permit) -> None:
        if permit.released:
            return
        permit.released = True
        with self._lock:
            if (
                permit.half_open
                and self._is_current_locked(permit)
                and self._state is CircuitState.HALF_OPEN
            ):
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
        self._semaphore.release()

    @asynccontextmanager
    async def guard(self) -> AsyncIterator[_Permit]:
        permit = await self.acquire()
        try:
            yield permit
        except (asyncio.CancelledError, GeneratorExit):
            self.cancel(permit)
            raise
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

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            self._maybe_recover_locked()
            now = self.clock()
            return {
                "name": self.name,
                "state": self._state.value,
                "generation": self._generation,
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
                "half_open_granted": self._half_open_granted,
                "half_open_in_flight": self._half_open_in_flight,
                "retry_after_sec": round(self._remaining_open_sec_locked(), 3)
                if self._state is CircuitState.OPEN
                else 0.0,
                "state_changed_ago_sec": round(max(0.0, now - self._state_changed_at), 3),
                "last_failure": self._last_failure,
            }


def disabled_snapshot(name: str = "llm") -> Dict[str, Any]:
    """未装配熔断器时返回结构稳定的占位快照。"""
    return {
        "name": name,
        "state": "disabled",
        "generation": 0,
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
        "half_open_granted": 0,
        "half_open_in_flight": 0,
        "retry_after_sec": 0.0,
        "state_changed_ago_sec": 0.0,
        "last_failure": "",
    }
