# -*- coding: utf-8 -*-
"""显式 StateGraph 驱动的并行深度研究工作流与人工审批门。"""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence

from src.core.llm import LLMClient

from .graph import Interrupt, SQLiteCheckpointer, StateGraph
from .grounding import verify_answer_grounding
from .tools import ToolRegistry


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


_COLLECTION_KEYS = ("snippets", "rows", "items", "documents", "pages")


def _has_substantive_evidence(finding: Optional[Dict[str, Any]]) -> bool:
    """校验 worker 结果不仅 ok=True，而且确实返回了非空实质数据（拦住 0 命中假阳性）。"""
    if not finding or not finding.get("ok"):
        return False
    result = finding.get("result")
    if not isinstance(result, dict) or not result:
        return False
    payload = {k: v for k, v in result.items() if k != "ok" and not k.startswith("_")}
    if not payload:
        return False
    collection_vals = [payload[k] for k in _COLLECTION_KEYS if k in payload and isinstance(payload[k], list)]
    if collection_vals and not any(len(lst) > 0 for lst in collection_vals):
        # 例如 {"ok": True, "snippets": [], "total": 0} 属于空检索，需触发 Critic 补充重查
        non_meta = {
            k: v for k, v in payload.items()
            if k not in _COLLECTION_KEYS and k not in ("total", "count", "mode", "domain", "degraded")
        }
        return any(bool(v) for v in non_meta.values())
    return True


class DeepResearchWorkflow:
    """Planner → Parallel Workers → Critic → Approval → Synthesizer。"""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        checkpointer: SQLiteCheckpointer,
        *,
        max_critic_retries: int = 1,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.checkpointer = checkpointer
        self.max_critic_retries = min(1, max(0, int(max_critic_retries)))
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
        result = await self.graph.ainvoke(
            state, run_id=run_id, session_id=sid, domain=domain
        )
        return self._public_result(result)

    async def resume(
        self, run_id: str, approved: bool, feedback: str = ""
    ) -> Dict[str, Any]:
        result = await self.graph.aresume(
            run_id,
            {"approved": bool(approved), "feedback": (feedback or "").strip()},
        )
        return self._public_result(result)

    def get_state(self, run_id: str) -> Optional[Dict[str, Any]]:
        if not run_id or not run_id.strip():
            return None
        record = self.checkpointer.load(run_id)
        if record is None:
            return None
        return self._public_result(record)

    async def _planner(self, state: Dict[str, Any]) -> Dict[str, Any]:
        names = self.tool_registry.list_names()
        prompt = (
            "你是研究规划器。把用户问题拆成 2 到 4 个可独立执行的子任务。"
            "只输出 JSON：{\"tasks\":[{\"query\":\"子问题\","
            "\"tool\":\"可用工具名\",\"arguments\":{\"query\":\"检索词\"}}]}。"
            f"可用工具：{names}。不要调用工具，不要输出其他文字。"
        )
        response = await self.llm_client.chat(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": state["question"]},
            ],
            temperature=0.0,
            max_tokens=1200,
        )
        tasks = self._normalize_tasks(_json_object(response.content).get("tasks"), names)
        if len(tasks) < 2:
            tasks.extend(self._fallback_tasks(state["question"], names)[len(tasks):])
        state["plan"] = tasks[:4]
        return {"plan": state["plan"], "active_tasks": state["plan"]}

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
        tasks = state.get("active_tasks") or state["plan"]
        findings = await asyncio.gather(*(self._run_worker(task) for task in tasks))
        evidence = list(state.get("evidence_texts", []))
        sources = {_source_key(src): src for src in state.get("sources", [])}
        for finding in findings:
            result = finding["result"]
            evidence.append(json.dumps(result, ensure_ascii=False, default=str))
            for source in result.get("_sources", []):
                if isinstance(source, dict):
                    sources.setdefault(_source_key(source), source)
        return {
            "worker_findings": [*state.get("worker_findings", []), *findings],
            "evidence_texts": evidence,
            "sources": list(sources.values()),
        }

    async def _run_worker(self, task: Dict[str, Any]) -> Dict[str, Any]:
        name = task.get("tool") or ""
        if not name:
            return {
                "task_id": task["id"], "query": task["query"], "tool": "",
                "ok": False, "latency_ms": 0.0,
                "result": {"ok": False, "error": "没有可用工具"},
            }
        result, latency_ms = await self.tool_registry.execute(
            name, task.get("arguments") or {}
        )
        return {
            "task_id": task["id"],
            "query": task["query"],
            "tool": name,
            "ok": bool(result.get("ok", True)),
            "latency_ms": latency_ms,
            "result": result,
        }

    async def _critic(self, state: Dict[str, Any]) -> Dict[str, Any]:
        tasks = state.get("active_tasks") or state["plan"]
        latest = {
            item["task_id"]: item
            for item in state.get("worker_findings", [])
            if item.get("task_id") in {task["id"] for task in tasks}
        }
        missing_task_ids = [
            task["id"]
            for task in tasks
            if not _has_substantive_evidence(latest.get(task["id"]))
        ]
        covered = len(tasks) - len(missing_task_ids)
        coverage = round(covered / len(tasks), 4) if tasks else 0.0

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
            "total_tasks": len(tasks),
            "missing_tasks": missing_task_ids,
            "grounding": grounding_dict,
            "retry_count": retries,
            "will_retry": will_retry,
            "supplemental_queries": list(previous_queries) if retries else [],
        }
        updates: Dict[str, Any] = {"critic_report": report}
        if will_retry:
            retry_tasks = self._supplemental_tasks(tasks, latest, retries + 1)
            report["supplemental_queries"].extend(task["query"] for task in retry_tasks)
            updates.update(active_tasks=retry_tasks, retry_count=retries + 1)
        return updates

    @staticmethod
    def _supplemental_tasks(
        tasks: List[Dict[str, Any]], latest: Dict[str, Any], retry: int
    ) -> List[Dict[str, Any]]:
        targets = [
            task for task in tasks if not _has_substantive_evidence(latest.get(task["id"]))
        ]
        if not targets:
            targets = tasks
        output: List[Dict[str, Any]] = []
        for index, task in enumerate(targets[:4], 1):
            item = dict(task)
            item["id"] = f"retry_{retry}_{index}"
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
        if state.get("approved") is False:
            return {"cancelled": True, "answer": ""}
        if state.get("require_approval") and state.get("approved") is not True:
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
        return {}

    @staticmethod
    def _approval_route(state: Dict[str, Any]) -> Optional[str]:
        return None if state.get("cancelled") else "synthesizer"

    async def _synthesizer(self, state: Dict[str, Any]) -> Dict[str, Any]:
        evidence = "\n\n".join(state.get("evidence_texts", []))[:50000]
        feedback = state.get("feedback") or "无"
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
        answer = response.content.strip()
        grounding = verify_answer_grounding(answer, state.get("evidence_texts", []))
        return {"answer": answer, "grounding": grounding.to_dict()}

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
        }
        for key in ("session_id", "domain"):
            if key in result:
                output[key] = result[key]
            elif key in state:
                output[key] = state[key]
        if result.get("error"):
            output["error"] = result["error"]
        return output

    def _public_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        return self.format_public_result(result)
