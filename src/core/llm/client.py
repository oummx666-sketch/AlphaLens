# -*- coding: utf-8 -*-
"""基于 AsyncOpenAI 的统一异步 LLM 客户端封装。

特性：
1. 支持普通 chat、流式 chat_stream、Function Calling 工具调用、JSON Schema 结构化输出。
2. 仅对限流 (429)、超时、网络异常和 5xx 服务端错误执行指数退避重试；4xx 客户端错误立即抛出。
3. 统计每次调用的 TokenUsage 与耗时 latency_ms，供可观测性追踪使用。
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Type, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments_json: str

    def parsed_arguments(self) -> Dict[str, Any]:
        if not self.arguments_json.strip():
            return {}
        return json.loads(self.arguments_json)


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str = ""


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    return False


class LLMClient:
    """异步 OpenAI 兼容 LLM 客户端。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        timeout: float = 120.0,
        max_retries: int = 3,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = client

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("未配置 DEEPSEEK_API_KEY，无法调用 LLM")
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,  # 由本类统一控制指数退避与可重试状态码
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2000,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
    ) -> LLMResponse:
        client = self._get_client()
        target_model = model or self.model

        kwargs: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = await client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                choice = resp.choices[0]
                msg = choice.message

                tool_calls: List[ToolCallRequest] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        tool_calls.append(
                            ToolCallRequest(
                                id=tc.id,
                                name=tc.function.name,
                                arguments_json=tc.function.arguments or "{}",
                            )
                        )

                raw_usage = getattr(resp, "usage", None)
                usage = TokenUsage(
                    prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
                    total_tokens=getattr(raw_usage, "total_tokens", 0) or 0,
                )
                return LLMResponse(
                    content=msg.content or "",
                    tool_calls=tool_calls,
                    usage=usage,
                    latency_ms=round(latency_ms, 2),
                    model=getattr(resp, "model", target_model) or target_model,
                    finish_reason=getattr(choice, "finish_reason", "") or "",
                )
            except Exception as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt >= self.max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

        assert last_exc is not None
        raise last_exc

    async def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2000,
        model: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """流式文本输出，供 FastAPI SSE 端点使用。"""
        client = self._get_client()
        target_model = model or self.model
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                stream = await client.chat.completions.create(
                    model=target_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield delta.content
                return
            except Exception as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt >= self.max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

        assert last_exc is not None
        raise last_exc

    async def structured_output(
        self,
        messages: List[Dict[str, Any]],
        schema_model: Type[TModel],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        model: Optional[str] = None,
    ) -> tuple[TModel, LLMResponse]:
        """约束模型输出严格匹配 Pydantic Schema 的 JSON，并校验解析。"""
        schema_json = json.dumps(schema_model.model_json_schema(), ensure_ascii=False)
        guided_messages = list(messages)
        schema_instruction = (
            "你必须严格输出单个合法 JSON 对象，字段需完全符合以下 JSON Schema，"
            "不要输出 markdown 代码围栏或任何多余文字：\n"
            f"{schema_json}"
        )
        if guided_messages and guided_messages[0].get("role") == "system":
            guided_messages[0] = {
                "role": "system",
                "content": guided_messages[0]["content"] + "\n\n" + schema_instruction,
            }
        else:
            guided_messages.insert(0, {"role": "system", "content": schema_instruction})

        resp = await self.chat(
            guided_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            model=model,
        )
        raw = resp.content.strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()

        parsed = schema_model.model_validate_json(raw)
        return parsed, resp
