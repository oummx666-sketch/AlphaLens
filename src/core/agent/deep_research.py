# -*- coding: utf-8 -*-
"""显式 StateGraph 驱动的并行深度研究工作流与人工审批门。"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.core.llm import LLMClient
from src.core.observability import Span, SpanCollector
from src.core.storage import SQLiteStore

from .graph import ClaimLostError, Interrupt, SQLiteCheckpointer, StateGraph
from .grounding import (
    extract_evidence_texts_from_tool_result,
    verify_answer_grounding,
)
from .guardrails import sanitize_tool_output, wrap_untrusted_evidence
from .tools import ToolRegistry

logger = logging.getLogger(__name__)

ROOT_SPAN_NAME = "deep_research.run"
TERMINAL_STATUSES = frozenset({"completed", "cancelled", "failed"})
_TRACE_STATUS = {"completed": "ok", "cancelled": "cancelled", "failed": "error"}


class _OffsetSpanCollector(SpanCollector):
    """在既有 SpanCollector 之上平移时间轴，供进程重启后接续同一张瀑布图。"""

    def __init__(self, offset_ms: float = 0.0, model: Optional[str] = None) -> None:
        super().__init__(model=model)
        self._offset_ms = max(float(offset_ms or 0.0), 0.0)

    def start_span(
        self,
        name: str,
        kind: str = "agent",
        attrs: Optional[Dict[str, Any]] = None,
    ) -> Span:
        span = super().start_span(name, kind=kind, attrs=attrs)
        span.start_ms += self._offset_ms
        return span

    def end_span(self, span: Span, status: str = "ok") -> Span:
        # 基类按「真实起点」计算 duration，这里临时还原偏移，结束后再补回
        span.start_ms -= self._offset_ms
        try:
            return super().end_span(span, status=status)
        finally:
            span.start_ms += self._offset_ms


@dataclass
class _RunSpanState:
    """单次运行（或单段重启续接）的 Span 上下文与既有基线。"""

    collector: _OffsetSpanCollector
    prior_spans: List[Dict[str, Any]] = field(default_factory=list)
    prior_usage: Dict[str, Any] = field(default_factory=dict)
    root: Optional[Span] = None


_CURRENT_RUN_SPANS: ContextVar[Optional[_RunSpanState]] = ContextVar(
    "alphalens_deep_research_spans", default=None
)


def _span_end_ms(spans: Optional[List[Dict[str, Any]]]) -> float:
    return max(
        (
            float(span.get("start_ms") or 0.0) + float(span.get("duration_ms") or 0.0)
            for span in spans or []
            if isinstance(span, dict)
        ),
        default=0.0,
    )


def _merge_spans(*groups: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """按 span_id 去重后按 start_ms 排序，保证重启前后两段拼成一条时间轴。"""
    merged: Dict[str, Dict[str, Any]] = {}
    for group in groups:
        for span in group or []:
            if isinstance(span, dict) and span.get("span_id"):
                merged[str(span["span_id"])] = dict(span)
    return sorted(
        merged.values(),
        key=lambda item: (float(item.get("start_ms") or 0.0), str(item.get("span_id"))),
    )


def _usage_totals(
    base: Optional[Dict[str, Any]], spans: Sequence[Span]
) -> Dict[str, Any]:
    prompt = int((base or {}).get("prompt_tokens") or 0)
    completion = int((base or {}).get("completion_tokens") or 0)
    cost = float((base or {}).get("est_cost_usd") or 0.0)
    for span in spans:
        prompt += int(span.prompt_tokens or 0)
        completion += int(span.completion_tokens or 0)
        cost += float(span.est_cost_usd or 0.0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "est_cost_usd": round(cost, 8),
    }


def _json_object(raw: str) -> Dict[str, Any]:
    """兼容代码围栏及少量前后缀文字，非法输出由调用方降级。"""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _source_key(source: Dict[str, Any]) -> str:
    return str(
        source.get("chunk_id")
        or f"{source.get('doc_id', '')}:{source.get('source', '')}:{source.get('page', '')}"
    )


# 仅描述本次检索的元信息键：无论取值如何都不构成"实质证据"
_META_KEYS = frozenset(
    {
        "query",
        "sql",
        "columns",
        "total",
        "count",
        "row_count",
        "mode",
        "domain",
        "degraded",
        "filters",
        "auto_filters_applied",
        "filter_fallback",
        "dropped_filters",
        "fallback_note",
        "rerank_degraded",
        "limit",
        "top_k",
        "message",
        "warning",
        "truncated",
        "ok",
        "error",
        "latency_ms",
        "tool",
        "arguments",
        "expression",
        "rank",
        "page",
        "score",
        "total_pages",
        "page_range",
    }
)
# 承载业务载荷的集合键：为空即说明本次检索 0 命中
_COLLECTION_KEYS = ("snippets", "rows", "items", "documents", "pages", "results")


def _is_blank(value: Any) -> bool:
    """空字符串 / 空集合 / None / False / 0 均视为"没有内容"。"""
    if value is None:
        return True
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    if isinstance(value, (int, float)):
        return value == 0
    return False


def _payload_has_content(payload: Dict[str, Any]) -> bool:
    """只留非元信息键后再判"有没有内容"；若存在业务集合键，严格以集合是否非空为准。"""
    business = {
        str(key): value
        for key, value in payload.items()
        if str(key) not in _META_KEYS and not str(key).startswith("_")
    }
    if not business:
        return False
    collections = {k: v for k, v in business.items() if k in _COLLECTION_KEYS}
    if collections:
        # 业务集合键存在（snippets/rows/items/...）时，全空即 0 命中，绝不拿回退说明/元信息兜底
        return any(not _is_blank(value) for value in collections.values())
    return any(not _is_blank(value) for value in business.values())


def _has_substantive_evidence(finding: Optional[Dict[str, Any]]) -> bool:
    """校验 worker 结果不仅 ok=True，而且确实返回了非空实质数据（拦住 0 命中假阳性）。

    兼容两种形态：工具原始结果平铺（{"ok": True, "snippets": [...]}）与
    worker finding 包装（{"ok": True, "task_id": ..., "result": {...}}）。
    """
    if not isinstance(finding, dict) or finding.get("ok") is not True:
        return False
    result = finding.get("result")
    if isinstance(result, dict):
        if result.get("ok") is False:
            return False
        return _payload_has_content(result)
    return _payload_has_content(finding)


class DeepResearchWorkflow:
    """Planner → Parallel Workers → Critic → Approval → Synthesizer。"""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        checkpointer: SQLiteCheckpointer,
        max_critic_retries: int = 1,
        sqlite_store: Optional[SQLiteStore] = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.checkpointer = checkpointer
        self.max_critic_retries = min(1, max(0, int(max_critic_retries)))
        self.sqlite_store = sqlite_store
        graph = StateGraph(max_steps=16)
        graph.add_node("planner", self._planner)
        graph.add_node("workers", self._workers)
        graph.add_node("critic", self._critic)
        graph.add_node("approval_gate", self._approval_gate)
        graph.add_node("synthesizer", self._synthesizer)
        graph.add_edge("planner", "workers")
        graph.add_edge("workers", "critic")
        graph.add_conditional_edges("critic", self._critic_route)
        graph.add_conditional_edges("approval_gate", self._approval_route)
        graph.set_entry_point("planner")
        self.graph = graph.compile(checkpointer=checkpointer)

    async def start(
        self,
        question: str,
        domain: str = "general",
        session_id: Optional[str] = None,
        require_approval: bool = True,
    ) -> Dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ValueError("question 不能为空")
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:10]}"
        state: Dict[str, Any] = {
            "question": question,
            "trace_id": f"tr_{uuid.uuid4().hex[:12]}",
            "require_approval": bool(require_approval),
            "plan": [],
            "active_tasks": [],
            "worker_findings": [],
            "critic_report": {},
            "retry_count": 0,
            "approved": None,
            "feedback": "",
            "answer": "",
            "sources": [],
            "grounding": {},
            "evidence_texts": [],
            "cancelled": False,
        }
        runtime = _RunSpanState(collector=_OffsetSpanCollector())
        runtime.root = runtime.collector.start_span(
            ROOT_SPAN_NAME,
            kind="agent",
            attrs={"run_id": run_id, "domain": domain, "resumed": False, "segment": 1},
        )
        token = _CURRENT_RUN_SPANS.set(runtime)
        claim_holder: Dict[str, Any] = {}
        cancelled_exc = False
        try:
            result = await self.graph.ainvoke(
                state,
                run_id=run_id,
                session_id=sid,
                domain=domain,
                defer_terminal_commit=True,
                claim_holder=claim_holder,
            )
        except asyncio.CancelledError:
            cancelled_exc = True
            if runtime.root is not None:
                runtime.root.status = "error"
            raise
        finally:
            runtime.collector.end_span(
                runtime.root, status="error" if cancelled_exc else "ok"
            )
            _CURRENT_RUN_SPANS.reset(token)
            if cancelled_exc and claim_holder.get("claim_token"):
                latest = await asyncio.shield(
                    asyncio.to_thread(self.checkpointer.load, run_id)
                )
                c_state = claim_holder.get("cancelled_state") or (
                    (latest or {}).get("state") if isinstance(latest, dict) else None
                )
                if isinstance(c_state, dict):
                    cancel_result = {
                        "run_id": run_id,
                        "status": "failed",
                        "current_node": str(
                            claim_holder.get("cancelled_node")
                            or (latest or {}).get("current_node")
                            or "planner"
                        ),
                        "state": c_state,
                        "error": str(
                            claim_holder.get("cancelled_error")
                            or c_state.get("error")
                            or "CancelledError: 研究执行被取消"
                        ),
                        "_claim_token": str(claim_holder["claim_token"]),
                    }
                    await asyncio.shield(
                        self._finalize(
                            sid, domain, cancel_result, runtime, raise_on_claim_lost=False
                        )
                    )
        await self._finalize(sid, domain, result, runtime)
        return self._public_result(result)

    async def resume(
        self, run_id: str, approved: bool, feedback: str = ""
    ) -> Dict[str, Any]:
        record = (
            await asyncio.to_thread(self.checkpointer.load, run_id)
            if (run_id or "").strip()
            else None
        )
        prior_state = (record or {}).get("state") or {}
        prior_spans = list(prior_state.get("spans") or [])
        sid = str((record or {}).get("session_id") or "") or None
        domain = str((record or {}).get("domain") or "general")
        segment = 1 + sum(
            1 for span in prior_spans if span.get("name") == ROOT_SPAN_NAME
        )
        runtime = _RunSpanState(
            collector=_OffsetSpanCollector(_span_end_ms(prior_spans)),
            prior_spans=prior_spans,
            prior_usage=dict(prior_state.get("usage") or {}),
        )
        runtime.root = runtime.collector.start_span(
            ROOT_SPAN_NAME,
            kind="agent",
            attrs={"run_id": run_id, "domain": domain, "resumed": True, "segment": segment},
        )
        token = _CURRENT_RUN_SPANS.set(runtime)
        claim_holder: Dict[str, Any] = {}
        cancelled_exc = False
        try:
            result = await self.graph.aresume(
                run_id,
                {"approved": bool(approved), "feedback": (feedback or "").strip()},
                defer_terminal_commit=True,
                claim_holder=claim_holder,
            )
        except asyncio.CancelledError:
            cancelled_exc = True
            if runtime.root is not None:
                runtime.root.status = "error"
            raise
        finally:
            runtime.collector.end_span(
                runtime.root, status="error" if cancelled_exc else "ok"
            )
            _CURRENT_RUN_SPANS.reset(token)
            if cancelled_exc and (run_id or "").strip() and claim_holder.get("claim_token"):
                latest = await asyncio.shield(
                    asyncio.to_thread(self.checkpointer.load, run_id)
                )
                c_state = claim_holder.get("cancelled_state") or (
                    (latest or {}).get("state") if isinstance(latest, dict) else None
                )
                if isinstance(c_state, dict):
                    cancel_result = {
                        "run_id": run_id,
                        "status": "failed",
                        "current_node": str(
                            claim_holder.get("cancelled_node")
                            or (latest or {}).get("current_node")
                            or "approval_gate"
                        ),
                        "state": c_state,
                        "error": str(
                            claim_holder.get("cancelled_error")
                            or c_state.get("error")
                            or "CancelledError: 恢复执行被取消"
                        ),
                        "_claim_token": str(claim_holder["claim_token"]),
                    }
                    await asyncio.shield(
                        self._finalize(
                            sid, domain, cancel_result, runtime, raise_on_claim_lost=False
                        )
                    )
        await self._finalize(sid, domain, result, runtime)
        return self._public_result(result)

    def _runtime(self) -> _RunSpanState:
        return _CURRENT_RUN_SPANS.get() or _RunSpanState(_OffsetSpanCollector())

    @staticmethod
    def _span_updates(runtime: _RunSpanState) -> Dict[str, Any]:
        return {
            "spans": _merge_spans(runtime.prior_spans, runtime.collector.to_list()),
            "usage": _usage_totals(runtime.prior_usage, runtime.collector.spans),
        }

    async def _finalize(
        self,
        session_id: Optional[str],
        domain: str,
        result: Dict[str, Any],
        runtime: _RunSpanState,
        *,
        raise_on_claim_lost: bool = True,
    ) -> None:
        """封存根段后在单一原子锁/事务临界区内验令牌、写 Trace 并一次性发布终态与标志。"""
        status = str(result.get("status") or "")
        if status == "failed" and runtime.root is not None:
            runtime.root.status = "error"
        spans = _merge_spans(runtime.prior_spans, runtime.collector.to_list())
        usage = _usage_totals(runtime.prior_usage, runtime.collector.spans)
        state = result.get("state")
        if not isinstance(state, dict):
            return
        state["spans"] = spans
        state["usage"] = usage
        if result.get("error") and not state.get("error"):
            state["error"] = result["error"]

        run_id = str(result["run_id"])
        current_node = str(result.get("current_node") or "approval_gate")
        claim_token = str(result.get("_claim_token") or "") or None
        interrupt_payload = result.get("interrupt") if status == "waiting_approval" else None

        if status == "waiting_approval":
            saved = await asyncio.to_thread(
                self.checkpointer.save,
                run_id,
                session_id=str(session_id or ""),
                domain=domain,
                status=status,
                current_node=current_node,
                state=state,
                interrupt=interrupt_payload,
                expected_claim_token=claim_token,
                clear_claim=True,
            )
            if not saved and raise_on_claim_lost:
                raise ClaimLostError(f"运行归属已失效，暂停快照回写被拒绝: {run_id}")
            return

        if status not in TERMINAL_STATUSES:
            return

        same_db_params = None
        ext_writer = None
        if self.sqlite_store is not None:
            findings = [
                item for item in state.get("worker_findings") or [] if isinstance(item, dict)
            ]
            tool_steps = [
                {
                    "step": index,
                    "tool_name": str(item.get("tool") or ""),
                    "ok": bool(item.get("ok")),
                    "latency_ms": float(item.get("latency_ms") or 0.0),
                    "arguments": {"query": item.get("query", "")},
                }
                for index, item in enumerate(findings, 1)
            ]
            trace_id = str(state.get("trace_id") or "")
            question = str(state.get("question") or "")
            total_latency_ms = _span_end_ms(spans)
            prompt_tokens = int(usage["prompt_tokens"])
            completion_tokens = int(usage["completion_tokens"])
            total_tokens = int(usage["total_tokens"])
            trace_status = _TRACE_STATUS[status]
            error_message = str(result.get("error") or state.get("error") or "") or None
            grounding = state.get("grounding") or {}
            answer = str(state.get("answer") or "") or None

            use_same_db = (
                isinstance(self.sqlite_store, SQLiteStore)
                and type(self.sqlite_store).save_trace is SQLiteStore.save_trace
                and "save_trace" not in getattr(self.sqlite_store, "__dict__", {})
                and Path(self.sqlite_store.db_path).resolve()
                == Path(self.checkpointer.db_path).resolve()
            )
            if use_same_db:
                same_db_params = (
                    trace_id,
                    session_id,
                    question,
                    None,
                    json.dumps(tool_steps, ensure_ascii=False),
                    round(float(total_latency_ms), 2),
                    0.0,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    trace_status,
                    error_message,
                    json.dumps(grounding, ensure_ascii=False),
                    json.dumps(spans, ensure_ascii=False),
                    domain,
                    answer,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            else:
                store_ref = self.sqlite_store

                def _write_external() -> None:
                    store_ref.save_trace(
                        trace_id=trace_id,
                        session_id=session_id,
                        question=question,
                        rewritten_query=None,
                        tool_steps=tool_steps,
                        total_latency_ms=total_latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        status=trace_status,
                        error_message=error_message,
                        grounding=grounding,
                        spans=spans,
                        domain=domain,
                        answer=answer,
                    )

                ext_writer = _write_external

        committed, trace_persisted = await asyncio.to_thread(
            self.checkpointer.commit_terminal_atomic,
            run_id,
            session_id=str(session_id or ""),
            domain=domain,
            status=status,
            current_node=current_node,
            state=state,
            expected_claim_token=claim_token,
            same_db_trace_params=same_db_params,
            external_trace_writer=ext_writer,
        )
        if not committed:
            if raise_on_claim_lost:
                raise ClaimLostError(f"运行归属已失效，终态与 Trace 提交被拒绝: {run_id}")
            return
        if trace_persisted is False:
            logger.warning("深度研究 Trace 落盘失败（已原子记录 trace_persisted=False）")

    def get_state(self, run_id: str) -> Optional[Dict[str, Any]]:
        if not run_id or not run_id.strip():
            return None
        record = self.checkpointer.load(run_id)
        if record is None:
            return None
        return self._public_result(record)

    async def _planner(self, state: Dict[str, Any]) -> Dict[str, Any]:
        runtime = self._runtime()
        collector = runtime.collector
        names = self.tool_registry.list_names()
        prompt = (
            "你是研究规划器。把用户问题拆成 2 到 4 个可独立执行的子任务。"
            "只输出 JSON：{\"tasks\":[{\"query\":\"子问题\","
            "\"tool\":\"可用工具名\",\"arguments\":{\"query\":\"检索词\"}}]}。"
            f"可用工具：{names}。不要调用工具，不要输出其他文字。"
        )
        with collector.span("planner", kind="agent") as span:
            response = await self.llm_client.chat(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": state["question"]},
                ],
                temperature=0.0,
                max_tokens=1200,
            )
            collector.record_tokens(
                span,
                getattr(response.usage, "prompt_tokens", 0),
                getattr(response.usage, "completion_tokens", 0),
                model=getattr(response, "model", "") or None,
            )
            tasks = self._normalize_tasks(_json_object(response.content).get("tasks"), names)
            if len(tasks) < 2:
                tasks.extend(self._fallback_tasks(state["question"], names)[len(tasks):])
            # 补齐后统一重排唯一 task_1..task_N，杜绝首项无效时出现重复 task_2
            normalized_plan = [
                {**dict(task), "id": f"task_{idx}"}
                for idx, task in enumerate(tasks[:4], 1)
            ]
            state["plan"] = normalized_plan
            span.attrs["task_count"] = len(state["plan"])
        return {
            "plan": state["plan"],
            "active_tasks": state["plan"],
            **self._span_updates(runtime),
        }

    def _normalize_tasks(self, raw: Any, names: Sequence[str]) -> List[Dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        tasks: List[Dict[str, Any]] = []
        for index, item in enumerate(raw[:4], 1):
            if not isinstance(item, dict):
                continue
            query = str(item.get("query") or "").strip()
            if not query:
                continue
            name = str(item.get("tool") or "").strip()
            if name not in names:
                name = names[0] if names else ""
            args = item.get("arguments")
            args = dict(args) if isinstance(args, dict) else {}
            if name == "rag_search":
                args.setdefault("query", query)
                args.setdefault("top_k", 5)
            tasks.append(
                {"id": f"task_{index}", "query": query, "tool": name, "arguments": args}
            )
        return tasks

    @staticmethod
    def _fallback_tasks(question: str, names: Sequence[str]) -> List[Dict[str, Any]]:
        name = names[0] if names else ""
        queries = [question, f"{question}；补充关键原文、数据与来源"]
        return [
            {
                "id": f"task_{index}",
                "query": query,
                "tool": name,
                "arguments": {"query": query, "top_k": 5} if name == "rag_search" else {"query": query},
            }
            for index, query in enumerate(queries, 1)
        ]

    async def _workers(self, state: Dict[str, Any]) -> Dict[str, Any]:
        runtime = self._runtime()
        collector = runtime.collector
        tasks = state.get("active_tasks") or state["plan"]
        with collector.span("workers", kind="agent", attrs={"task_count": len(tasks)}) as span:
            findings = await asyncio.gather(
                *(self._run_worker(task, collector) for task in tasks)
            )
            evidence = list(state.get("evidence_texts", []))
            sources = {_source_key(src): src for src in state.get("sources", [])}
            for finding in findings:
                raw_result = finding["result"]
                clean_result, injection_hits = sanitize_tool_output(raw_result)
                finding["result"] = clean_result
                if injection_hits:
                    with collector.span(
                        "guardrail.sanitize",
                        kind="guardrail",
                        attrs={"tool": finding.get("tool", ""), "matched_rules": injection_hits},
                    ):
                        pass
                evidence.extend(extract_evidence_texts_from_tool_result(clean_result))
                for source in clean_result.get("_sources", []):
                    if isinstance(source, dict):
                        sources.setdefault(_source_key(source), source)
            span.attrs["finding_count"] = len(findings)
        return {
            "worker_findings": [*state.get("worker_findings", []), *findings],
            "evidence_texts": evidence,
            "sources": list(sources.values()),
            **self._span_updates(runtime),
        }

    async def _run_worker(
        self, task: Dict[str, Any], collector: Optional[SpanCollector] = None
    ) -> Dict[str, Any]:
        name = task.get("tool") or ""
        # 补查任务记回原始题号，Critic 才能始终以原计划为分母统计覆盖率
        origin_task_id = str(task.get("origin_task_id") or task["id"])
        span = (
            collector.start_span(
                "worker.task",
                kind="tool",
                attrs={
                    "task_id": task["id"],
                    "task": str(task.get("query") or "")[:80],
                    "tool": name,
                },
            )
            if collector is not None
            else None
        )
        if not name:
            if span is not None and collector is not None:
                span.attrs["ok"] = False
                collector.end_span(span, status="error")
            return {
                "task_id": task["id"], "origin_task_id": origin_task_id,
                "query": task["query"], "tool": "",
                "ok": False, "latency_ms": 0.0,
                "result": {"ok": False, "error": "没有可用工具"},
            }
        result, latency_ms = await self.tool_registry.execute(
            name, task.get("arguments") or {}
        )
        if span is not None and collector is not None:
            span.attrs.update({"ok": bool(result.get("ok", True)), "latency_ms": round(latency_ms, 2)})
            collector.end_span(span, status="ok" if result.get("ok", True) else "error")
        return {
            "task_id": task["id"],
            "origin_task_id": origin_task_id,
            "query": task["query"],
            "tool": name,
            "ok": bool(result.get("ok", True)),
            "latency_ms": latency_ms,
            "result": result,
        }

    async def _critic(self, state: Dict[str, Any]) -> Dict[str, Any]:
        runtime = self._runtime()
        collector = runtime.collector
        # 覆盖率分母恒为原始计划，补查只覆盖对应原题的判定，不再缩小分母
        plan_tasks = [task for task in state.get("plan") or [] if isinstance(task, dict)]
        by_origin: Dict[str, Dict[str, Any]] = {}
        for item in state.get("worker_findings") or []:
            if not isinstance(item, dict):
                continue
            origin = str(item.get("origin_task_id") or item.get("task_id") or "")
            if origin:
                by_origin[origin] = item  # 同一原题的补查结果后到覆盖先到
        with collector.span("critic", kind="grounding") as span:
            missing_task_ids = [
                task["id"]
                for task in plan_tasks
                if not _has_substantive_evidence(by_origin.get(task["id"]))
            ]
            covered = len(plan_tasks) - len(missing_task_ids)
            coverage = round(covered / len(plan_tasks), 4) if plan_tasks else 0.0

            # 不再用工具结果自证工具结果；仅在已有待核验草稿时执行 grounding，否则明确延后至 Synthesizer 答案级核验
            draft_answer = str(state.get("draft_answer") or "").strip()
            if draft_answer:
                grounding_dict = verify_answer_grounding(
                    draft_answer, state.get("evidence_texts", [])
                ).to_dict()
                grounding_ok = grounding_dict["unsupported_rate"] == 0.0
            else:
                grounding_dict = {
                    "stage": "deferred_to_synthesizer",
                    "total_numbers": 0,
                    "grounded_numbers": 0,
                    "unsupported_numbers": [],
                    "unsupported_rate": 0.0,
                }
                grounding_ok = True

            passed = coverage == 1.0 and grounding_ok
            retries = int(state.get("retry_count", 0))
            will_retry = not passed and retries < self.max_critic_retries
            previous_queries = state.get("critic_report", {}).get("supplemental_queries", [])
            report = {
                "passed": passed,
                "coverage": coverage,
                "covered_tasks": covered,
                "total_tasks": len(plan_tasks),
                "missing_tasks": missing_task_ids,
                "grounding": grounding_dict,
                "retry_count": retries,
                "will_retry": will_retry,
                "supplemental_queries": list(previous_queries) if retries else [],
            }
            updates: Dict[str, Any] = {"critic_report": report}
            if will_retry:
                retry_tasks = self._supplemental_tasks(plan_tasks, by_origin, retries + 1)
                report["supplemental_queries"].extend(task["query"] for task in retry_tasks)
                updates.update(active_tasks=retry_tasks, retry_count=retries + 1)
            span.attrs.update(
                {
                    "substantive": passed,
                    "retry": will_retry,
                    "retry_count": retries,
                    "missing_tasks": len(missing_task_ids),
                }
            )
        updates.update(self._span_updates(runtime))
        return updates

    @staticmethod
    def _supplemental_tasks(
        tasks: List[Dict[str, Any]], latest: Dict[str, Any], retry: int
    ) -> List[Dict[str, Any]]:
        # 只为未通过的原任务派生补查，已通过的任务绝不重复检索
        targets = [
            task for task in tasks if not _has_substantive_evidence(latest.get(task["id"]))
        ]
        output: List[Dict[str, Any]] = []
        for index, task in enumerate(targets[:4], 1):
            item = dict(task)
            item["id"] = f"retry_{retry}_{index}"
            item["origin_task_id"] = str(task.get("origin_task_id") or task["id"])
            item["query"] = f"{task['query']}；重新检索并核对缺失证据与数字"
            args = dict(task.get("arguments") or {})
            if "query" in args:
                args["query"] = item["query"]
            item["arguments"] = args
            output.append(item)
        return output

    @staticmethod
    def _critic_route(state: Dict[str, Any]) -> str:
        return "workers" if state["critic_report"].get("will_retry") else "approval_gate"

    async def _approval_gate(self, state: Dict[str, Any]) -> Dict[str, Any]:
        runtime = self._runtime()
        collector = runtime.collector
        span = collector.start_span("approval_gate", kind="agent")
        if state.get("approved") is False:
            span.attrs["outcome"] = "cancelled"
            collector.end_span(span)
            return {"cancelled": True, "answer": "", **self._span_updates(runtime)}
        if state.get("require_approval") and state.get("approved") is not True:
            # 暂停不是错误：标记为 ok 并写明 waiting_approval，同时把本段 Span 直接并入待保存 state
            span.attrs["outcome"] = "waiting_approval"
            collector.end_span(span)
            state.update(self._span_updates(runtime))
            raise Interrupt(
                {
                    "type": "research_approval",
                    "message": "研究证据已归集，请批准生成最终报告或取消。",
                    "plan": state.get("plan", []),
                    "worker_findings": state.get("worker_findings", []),
                    "critic_report": state.get("critic_report", {}),
                },
                next_node="approval_gate",
            )
        span.attrs["outcome"] = "approved"
        collector.end_span(span)
        return self._span_updates(runtime)

    @staticmethod
    def _approval_route(state: Dict[str, Any]) -> Optional[str]:
        return None if state.get("cancelled") else "synthesizer"

    async def _synthesizer(self, state: Dict[str, Any]) -> Dict[str, Any]:
        runtime = self._runtime()
        collector = runtime.collector
        raw_evidence = "\n\n".join(state.get("evidence_texts", []))[:50000]
        evidence = wrap_untrusted_evidence(raw_evidence, source="deep_research_workers")
        feedback = state.get("feedback") or "无"
        with collector.span(
            "synthesizer", kind="agent", attrs={"evidence_chars": len(evidence)}
        ) as span:
            response = await self.llm_client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是深度研究报告撰写器。只能依据给定工具证据回答，"
                            "关键结论标注来源文档与页码；证据不足须明确说明，禁止编造数字。"
                            "输出结构清晰的中文最终研报，不要描述内部节点。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"研究问题：{state['question']}\n审批补充意见：{feedback}\n"
                            f"研究计划：{json.dumps(state.get('plan', []), ensure_ascii=False)}\n"
                            f"工具证据：\n{evidence}"
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=3000,
            )
            collector.record_tokens(
                span,
                getattr(response.usage, "prompt_tokens", 0),
                getattr(response.usage, "completion_tokens", 0),
                model=getattr(response, "model", "") or None,
            )
            answer = response.content.strip()
            # 生成与核验严格共享同一批截断后的证据，杜绝未展示给模型的尾部撑起核验通过
            grounding = verify_answer_grounding(answer, [raw_evidence] if raw_evidence else [])
        return {
            "answer": answer,
            "grounding": grounding.to_dict(),
            **self._span_updates(runtime),
        }

    @staticmethod
    def format_public_result(result: Dict[str, Any]) -> Dict[str, Any]:
        """纯函数格式化断点/运行结果为对外公开响应，供 API 只读查询零开销复用。"""
        state = result.get("state") or {}
        output = {
            "run_id": result["run_id"],
            "status": result["status"],
            "current_node": result["current_node"],
            "plan": state.get("plan", []),
            "worker_findings": state.get("worker_findings", []),
            "critic_report": state.get("critic_report", {}),
            "interrupt": result.get("interrupt"),
            "answer": state.get("answer", ""),
            "sources": state.get("sources", []),
            "grounding": state.get("grounding", {}),
            "trace_id": state.get("trace_id", ""),
            "spans": state.get("spans", []),
            "usage": state.get("usage", {}),
        }
        for key in ("session_id", "domain"):
            if key in result and result[key] not in (None, ""):
                output[key] = result[key]
            elif key in state and state[key] not in (None, ""):
                output[key] = state[key]
        if "trace_persisted" in state and state["trace_persisted"] is not None:
            output["trace_persisted"] = bool(state["trace_persisted"])
        err_msg = result.get("error") or state.get("error")
        if err_msg:
            output["error"] = str(err_msg)
        return output

    def _public_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        return self.format_public_result(result)
