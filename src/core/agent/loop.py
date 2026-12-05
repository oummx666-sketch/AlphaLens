# -*- coding: utf-8 -*-
"""原生 OpenAI Function Calling 手写多步规划循环（支持并行 Tool Call 与 SSE 事件流）。"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

from src.core.llm import LLMClient, TokenUsage
from src.core.storage import SQLiteStore

from .memory import ConversationMemory
from .tools import ToolRegistry

BASE_SYSTEM_PROMPT = """你是 AlphaLens 智能分析助手。请通过调用可用工具获取真实证据后再作答。

通用原则：
1. 严禁编造数据或凭记忆回答具体文档数字；必须基于工具返回结果作答。
2. 面对多步骤或复合问题时，合理规划工具调用顺序；互不依赖的查询可以在同一轮并行发起多个工具调用。
3. 如果某工具返回报错，仔细阅读错误信息并在下一轮修正参数后重试，不要直接放弃。
4. 回答中每一个关键结论都需注明来源文档与页码（或 SQL/计算依据）。
5. 如果检索与数据库均找不到相关依据，直接说明资料中未披露，绝不臆测。"""


@dataclass
class ToolStep:
    step: int
    tool_name: str
    arguments: Dict[str, Any]
    ok: bool
    latency_ms: float
    result_preview: str


@dataclass
class AgentResult:
    trace_id: str
    session_id: str
    question: str
    rewritten_query: str
    answer: str
    tool_steps: List[ToolStep] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "question": self.question,
            "rewritten_query": self.rewritten_query,
            "answer": self.answer,
            "tool_steps": [asdict(s) for s in self.tool_steps],
            "sources": self.sources,
            "usage": asdict(self.usage),
            "latency_ms": self.latency_ms,
        }


def _merge_usage(acc: TokenUsage, delta: TokenUsage) -> None:
    acc.prompt_tokens += delta.prompt_tokens
    acc.completion_tokens += delta.completion_tokens
    acc.total_tokens += delta.total_tokens


def _build_tool_message_payload(raw_result: Dict[str, Any], max_chars: int = 7500) -> str:
    """剔除内部 _sources 字段后序列化为紧凑 JSON 喂回模型，防止单次返回撑爆上下文。"""
    clean = {k: v for k, v in raw_result.items() if not k.startswith("_")}
    text = json.dumps(clean, ensure_ascii=False)
    if len(text) > max_chars:
        text = text[:max_chars] + "...(已截断)"
    return text


class AgentEngine:
    """领域无关的原生 Function Calling 多步规划引擎。"""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        memory: ConversationMemory,
        sqlite_store: SQLiteStore,
        system_prompt_addon: str = "",
        max_steps: int = 6,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.memory = memory
        self.sqlite_store = sqlite_store
        self.system_prompt_addon = system_prompt_addon.strip()
        self.max_steps = max(1, max_steps)

    def _compose_system_prompt(self, summary: str) -> str:
        parts = [BASE_SYSTEM_PROMPT]
        if self.system_prompt_addon:
            parts.append(self.system_prompt_addon)
        if summary.strip():
            parts.append(f"【更早对话摘要（仅供参考背景）】\n{summary.strip()}")
        return "\n\n".join(parts)

    async def run_stream(
        self,
        question: str,
        *,
        session_id: Optional[str] = None,
        domain: str = "general",
    ) -> AsyncIterator[Dict[str, Any]]:
        """执行多步规划并持续产出结构化事件（供 CLI 与 FastAPI SSE 共用）。"""
        t0 = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:10]}"
        self.sqlite_store.ensure_session(sid, title=question[:60], domain=domain)

        total_usage = TokenUsage()
        tool_steps: List[ToolStep] = []
        sources_map: Dict[str, Dict[str, Any]] = {}

        yield {"event": "trace_start", "trace_id": trace_id, "session_id": sid}

        try:
            # 1. 加载多轮上下文 + 必要时进行指代消解与 Query 改写
            mem_ctx = self.memory.load_context(sid)
            rewritten_query, rw_usage = await self.memory.rewrite_query(
                question, mem_ctx, self.llm_client
            )
            _merge_usage(total_usage, rw_usage)
            if rewritten_query != question.strip():
                yield {
                    "event": "query_rewritten",
                    "original": question.strip(),
                    "rewritten": rewritten_query,
                }

            # 2. 组装 messages（系统提示 + 历史窗口消息 + 当前提问）
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": self._compose_system_prompt(mem_ctx.summary)}
            ]
            for m in mem_ctx.recent_messages:
                if m["role"] in ("user", "assistant"):
                    messages.append({"role": m["role"], "content": str(m["content"])})

            user_content = question.strip()
            if rewritten_query != user_content:
                user_content = (
                    f"{user_content}\n\n"
                    f"（结合上文解析的完整问题：{rewritten_query}）"
                )
            messages.append({"role": "user", "content": user_content})

            tools_schema = self.tool_registry.to_openai_tools()
            final_answer = ""
            streamed_in_fallback = False

            # 3. 手写原生 Function Calling 多步规划循环
            for step_idx in range(1, self.max_steps + 1):
                resp = await self.llm_client.chat(
                    messages,
                    temperature=0.1,
                    tools=tools_schema if tools_schema else None,
                    tool_choice="auto" if tools_schema else None,
                )
                _merge_usage(total_usage, resp.usage)

                if not resp.tool_calls:
                    final_answer = resp.content.strip()
                    break

                # 把 assistant 的 tool_calls 意图记录进对话轨迹
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_json,
                                },
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )

                for tc in resp.tool_calls:
                    try:
                        parsed_args = tc.parsed_arguments()
                    except Exception:
                        parsed_args = {"raw": tc.arguments_json}
                    yield {
                        "event": "tool_start",
                        "step": step_idx,
                        "tool_name": tc.name,
                        "arguments": parsed_args,
                    }

                # 同一轮的多个工具调用通过 asyncio.gather 并发执行
                exec_tasks = [
                    self.tool_registry.execute(tc.name, tc.arguments_json)
                    for tc in resp.tool_calls
                ]
                exec_results = await asyncio.gather(*exec_tasks)

                for tc, (res_dict, t_ms) in zip(resp.tool_calls, exec_results):
                    try:
                        parsed_args = tc.parsed_arguments()
                    except Exception:
                        parsed_args = {"raw": tc.arguments_json}

                    # 收集检索工具产出的原文来源用于页面引用展示
                    for src in res_dict.get("_sources", []):
                        key = str(src.get("chunk_id") or f"{src.get('source')}:{src.get('page')}")
                        if key not in sources_map:
                            sources_map[key] = src

                    payload_str = _build_tool_message_payload(res_dict)
                    preview = payload_str[:220]
                    step_obj = ToolStep(
                        step=step_idx,
                        tool_name=tc.name,
                        arguments=parsed_args,
                        ok=bool(res_dict.get("ok", True)),
                        latency_ms=t_ms,
                        result_preview=preview,
                    )
                    tool_steps.append(step_obj)

                    yield {
                        "event": "tool_end",
                        "step": step_idx,
                        "tool_name": tc.name,
                        "ok": step_obj.ok,
                        "latency_ms": t_ms,
                        "result_preview": preview,
                    }

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": payload_str,
                        }
                    )
            else:
                # 达到最大步数仍未自然停止：剥除 tools 强制基于已有证据流式收敛输出，杜绝死循环
                messages.append(
                    {
                        "role": "system",
                        "content": "已达到最大工具调用轮次。请立即停止调用工具，直接基于上面已收集的证据汇总给出清晰、完整的回答。",
                    }
                )
                chunks_buf: List[str] = []
                async for delta in self.llm_client.chat_stream(messages, temperature=0.1):
                    chunks_buf.append(delta)
                    yield {"event": "token", "delta": delta}
                final_answer = "".join(chunks_buf).strip()
                streamed_in_fallback = True

            # 循环内自然收敛得到 final_answer 时，统一按段产出 token 事件保持流式契约一致
            if final_answer and not streamed_in_fallback:
                step_size = 24
                for i in range(0, len(final_answer), step_size):
                    yield {"event": "token", "delta": final_answer[i : i + step_size]}

            total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            sources_list = list(sources_map.values())

            # 4. 持久化多轮会话与全链路 Trace
            self.sqlite_store.append_message(sid, "user", question.strip())
            self.sqlite_store.append_message(
                sid,
                "assistant",
                final_answer,
                tool_calls=[asdict(s) for s in tool_steps],
                sources=sources_list,
            )
            self.sqlite_store.save_trace(
                trace_id=trace_id,
                session_id=sid,
                question=question.strip(),
                rewritten_query=rewritten_query,
                tool_steps=[asdict(s) for s in tool_steps],
                total_latency_ms=total_latency_ms,
                prompt_tokens=total_usage.prompt_tokens,
                completion_tokens=total_usage.completion_tokens,
                total_tokens=total_usage.total_tokens,
                status="ok",
            )
            await self.memory.maybe_compress_summary(sid, self.llm_client)

            result = AgentResult(
                trace_id=trace_id,
                session_id=sid,
                question=question.strip(),
                rewritten_query=rewritten_query,
                answer=final_answer,
                tool_steps=tool_steps,
                sources=sources_list,
                usage=total_usage,
                latency_ms=total_latency_ms,
            )
            yield {"event": "done", "result": result.to_dict()}
        except Exception as exc:
            total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.sqlite_store.save_trace(
                trace_id=trace_id,
                session_id=sid,
                question=question.strip(),
                rewritten_query=None,
                tool_steps=[asdict(s) for s in tool_steps],
                total_latency_ms=total_latency_ms,
                prompt_tokens=total_usage.prompt_tokens,
                completion_tokens=total_usage.completion_tokens,
                total_tokens=total_usage.total_tokens,
                status="error",
                error_message=f"{type(exc).__name__}: {exc}",
            )
            yield {"event": "error", "trace_id": trace_id, "message": str(exc)}
            raise

    async def run(
        self,
        question: str,
        *,
        session_id: Optional[str] = None,
        domain: str = "general",
    ) -> AgentResult:
        """非流式便捷入口，返回完整 AgentResult。"""
        final_dict: Optional[Dict[str, Any]] = None
        async for ev in self.run_stream(question, session_id=session_id, domain=domain):
            if ev.get("event") == "done":
                final_dict = ev["result"]
        assert final_dict is not None
        return AgentResult(
            trace_id=final_dict["trace_id"],
            session_id=final_dict["session_id"],
            question=final_dict["question"],
            rewritten_query=final_dict["rewritten_query"],
            answer=final_dict["answer"],
            tool_steps=[ToolStep(**s) for s in final_dict["tool_steps"]],
            sources=final_dict["sources"],
            usage=TokenUsage(**final_dict["usage"]),
            latency_ms=final_dict["latency_ms"],
        )
