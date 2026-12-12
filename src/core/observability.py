# -*- coding: utf-8 -*-
"""轻量 OTel 风格 Span 采集器（纯标准库：父子层级、耗时、Token 与成本估算、异常状态）。"""
from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

# 单位：美元 / 1K token，值为 (输入单价, 输出单价)
DEFAULT_PRICING: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "gpt-4.1-mini": (0.0004, 0.0016),
    "qwen-plus": (0.0004, 0.0012),
    "qwen-turbo": (0.0003, 0.0006),
    "deepseek-chat": (0.00027, 0.0011),
}
# 未知模型统一走通用兜底单价，绝不因模型名未知而报错
FALLBACK_PRICING: Tuple[float, float] = (0.001, 0.002)


@dataclass
class Span:
    """单条链路片段：时间以 collector 起点为基准的毫秒偏移，便于前端直接画瀑布图。"""

    span_id: str
    parent_id: Optional[str]
    name: str
    kind: str = "agent"
    start_ms: float = 0.0
    duration_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens: int = 0
    est_cost_usd: float = 0.0
    status: str = "ok"
    attrs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "start_ms": round(self.start_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens": self.tokens,
            "est_cost_usd": round(self.est_cost_usd, 8),
            "status": self.status,
            "attrs": dict(self.attrs),
        }


# 模块级上下文栈：每项为 (collector 标识, span)，只用于父子继承，不持有 collector 引用
_SPAN_STACK: ContextVar[Tuple[Tuple[str, Span], ...]] = ContextVar(
    "alphalens_span_stack", default=()
)


class SpanCollector:
    """请求级 Span 采集器：一次 Agent 运行创建一个实例，最终 to_list() 直接进 JSON。"""

    def __init__(
        self,
        model: Optional[str] = None,
        pricing: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        self.model = model
        self.pricing: Dict[str, Tuple[float, float]] = dict(DEFAULT_PRICING)
        if pricing:
            self.pricing.update(pricing)
        self._collector_key = uuid.uuid4().hex[:12]
        self._t0 = time.perf_counter()
        self._spans: List[Span] = []
        self._tokens: Dict[str, Any] = {}

    # ---------- 上下文栈 ----------
    def _current_parent_id(self) -> Optional[str]:
        for key, span in reversed(_SPAN_STACK.get()):
            if key == self._collector_key:
                return span.span_id
        return None

    # ---------- 显式接口 ----------
    def start_span(
        self,
        name: str,
        kind: str = "agent",
        attrs: Optional[Dict[str, Any]] = None,
    ) -> Span:
        span = Span(
            span_id=uuid.uuid4().hex[:16],
            parent_id=self._current_parent_id(),
            name=name,
            kind=kind,
            start_ms=(time.perf_counter() - self._t0) * 1000.0,
            attrs=dict(attrs or {}),
        )
        self._spans.append(span)
        self._tokens[span.span_id] = _SPAN_STACK.set(
            _SPAN_STACK.get() + ((self._collector_key, span),)
        )
        return span

    def end_span(self, span: Span, status: str = "ok") -> Span:
        if span.status != "error":
            span.status = status
        span.duration_ms = max(
            (time.perf_counter() - self._t0) * 1000.0 - span.start_ms, 0.0
        )
        token = self._tokens.pop(span.span_id, None)
        if token is not None:
            try:
                _SPAN_STACK.reset(token)
            except (ValueError, RuntimeError):
                stack = tuple(
                    item
                    for item in _SPAN_STACK.get()
                    if item[1].span_id != span.span_id
                )
                _SPAN_STACK.set(stack)
        return span

    @contextmanager
    def span(
        self,
        name: str,
        kind: str = "agent",
        attrs: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Span]:
        """嵌套安全：进入时继承当前父 span，退出时自动补 duration_ms（同步 with 即可）。"""
        span = self.start_span(name, kind=kind, attrs=attrs)
        try:
            yield span
        except BaseException:
            self.end_span(span, status="error")
            raise
        else:
            self.end_span(span, status="ok")

    def record_tokens(
        self,
        span: Span,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        model: Optional[str] = None,
    ) -> float:
        """累加 token 并按每 1K token 单价折算美元成本，返回该 span 的累计费用。"""
        p = max(int(prompt_tokens or 0), 0)
        c = max(int(completion_tokens or 0), 0)
        in_rate, out_rate = self.pricing.get(
            model or self.model or "", FALLBACK_PRICING
        )
        span.prompt_tokens += p
        span.completion_tokens += c
        span.tokens += p + c
        span.est_cost_usd += (p / 1000.0) * in_rate + (c / 1000.0) * out_rate
        return span.est_cost_usd

    # ---------- 汇总 ----------
    def to_list(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in sorted(self._spans, key=lambda s: s.start_ms)]

    @property
    def spans(self) -> List[Span]:
        return list(self._spans)

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens for s in self._spans)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(s.est_cost_usd for s in self._spans), 8)
