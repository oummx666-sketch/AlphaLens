# -*- coding: utf-8 -*-
"""零新增依赖的异步 MCP Client：Streamable HTTP、stdio 与 ToolRegistry 桥接。"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx

from src.core.agent.tools import ToolSpec

from .server import MCP_PROTOCOL_VERSION


class MCPError(RuntimeError):
    def __init__(self, message: str, *, code: Optional[int] = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class MCPClient:
    """单个 MCP Server 的异步客户端；HTTP 与 stdio 共用一套 JSON-RPC 接口。"""

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        command: Optional[Sequence[str]] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 15.0,
        cwd: Optional[str | Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        if bool(url) == bool(command):
            raise ValueError("必须且只能提供 HTTP url 或 stdio command")
        self.url = url
        self.command = list(command or [])
        self.timeout = max(0.1, float(timeout))
        self.cwd = str(cwd) if cwd is not None else None
        self.env = env
        self._transport = transport
        self._headers = headers
        self._http: Optional[httpx.AsyncClient] = None
        self._process: Optional[asyncio.subprocess.Process] = None
        self._stdio_lock = asyncio.Lock()
        self._next_request_id = 0
        self._closed = False

    async def __aenter__(self) -> "MCPClient":
        self._closed = False
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _request_id(self) -> int:
        self._next_request_id += 1
        return self._next_request_id

    def _http_client(self) -> httpx.AsyncClient:
        if self._closed:
            raise MCPError("MCP Client 已关闭")
        if self._http is None:
            self._http = httpx.AsyncClient(
                transport=self._transport,
                headers=self._headers,
                timeout=self.timeout,
            )
        return self._http

    async def _start_process(self) -> asyncio.subprocess.Process:
        if self._closed:
            raise MCPError("MCP Client 已关闭")
        if self._process is None:
            env = os.environ.copy()
            if self.env:
                env.update(self.env)
            self._process = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=4 * 1024 * 1024,
                cwd=self.cwd,
                env=env,
            )
        return self._process

    async def _reset_process(self, *, graceful: bool = False) -> None:
        """超时/取消或正常关闭时清理子进程；graceful=True 先等待 stdin EOF 优雅退出。"""
        process = self._process
        self._process = None
        if process is None:
            return
        if process.stdin is not None and not process.stdin.is_closing():
            process.stdin.close()
        if process.returncode is None:
            if graceful:
                try:
                    await asyncio.wait_for(process.wait(), timeout=min(2.0, self.timeout))
                    return
                except asyncio.TimeoutError:
                    pass
            try:
                process.terminate()
            except ProcessLookupError:
                return
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                try:
                    process.kill()
                except ProcessLookupError:
                    return
                await process.wait()

    @staticmethod
    def _check_response(payload: Any, request_id: int) -> Dict[str, Any]:
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            raise MCPError("非法 JSON-RPC 2.0 响应")
        if payload.get("id") != request_id:
            raise MCPError(f"响应 ID 不匹配: 期望 {request_id}，实际 {payload.get('id')}")
        if "error" in payload:
            error = payload["error"] or {}
            message = str(error.get("message") or "远程 JSON-RPC 错误")
            if error.get("data") not in (None, ""):
                message += f": {error['data']}"
            raise MCPError(message, code=error.get("code"), data=error.get("data"))
        if "result" not in payload:
            raise MCPError("JSON-RPC 响应缺少 result")
        result = payload["result"]
        if not isinstance(result, dict):
            raise MCPError("MCP result 必须为对象")
        return result

    async def _http_send(self, message: Dict[str, Any], expect_response: bool) -> Optional[Dict[str, Any]]:
        if not self.url:
            raise MCPError("未配置 HTTP URL")
        response = await self._http_client().post(self.url, json=message)
        response.raise_for_status()
        if not expect_response:
            return None
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise MCPError(f"MCP HTTP 响应不是合法 JSON: {exc}") from exc
        return self._check_response(payload, message["id"])

    async def _stdio_send(self, message: Dict[str, Any], expect_response: bool) -> Optional[Dict[str, Any]]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout
        async with self._stdio_lock:
            process = await self._start_process()
            if process.stdin is None or process.stdout is None:
                await self._reset_process(graceful=False)
                raise MCPError("stdio 子进程管道不可用")
            wrote = False
            try:
                data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
                process.stdin.write(data)
                wrote = True
                rem = max(0.05, deadline - loop.time())
                await asyncio.wait_for(process.stdin.drain(), rem)
                if not expect_response:
                    return None
                rem = max(0.05, deadline - loop.time())
                line = await asyncio.wait_for(process.stdout.readline(), rem)
            except asyncio.CancelledError:
                if wrote:
                    await asyncio.shield(self._reset_process(graceful=False))
                raise
            except (BrokenPipeError, ConnectionResetError) as exc:
                await self._reset_process(graceful=False)
                raise MCPError("stdio 子进程连接已断开") from exc
            except ValueError as exc:
                await self._reset_process(graceful=False)
                raise MCPError(f"stdio 响应超出单行缓冲上限: {exc}") from exc
            except asyncio.TimeoutError as exc:
                await self._reset_process(graceful=False)
                raise MCPError(f"stdio 请求超时（>{self.timeout}s）") from exc
            if not line:
                returncode = process.returncode
                await self._reset_process(graceful=False)
                raise MCPError(f"stdio 子进程提前退出，returncode={returncode}")
            try:
                payload = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                await self._reset_process(graceful=False)
                raise MCPError(f"stdio 响应不是合法 JSON: {exc}") from exc
            try:
                return self._check_response(payload, message["id"])
            except MCPError as exc:
                if "响应 ID 不匹配" in str(exc):
                    await self._reset_process(graceful=False)
                raise

    async def _request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        message: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._request_id(),
            "method": method,
        }
        if params is not None:
            message["params"] = params
        sender = self._http_send if self.url else self._stdio_send
        result = await sender(message, True)
        assert result is not None
        return result

    async def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        sender = self._http_send if self.url else self._stdio_send
        await sender(message, False)

    async def initialize(self) -> Dict[str, Any]:
        result = await self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "alphalens-mcp-client", "version": "0.9.5"},
            },
        )
        await self._notify("notifications/initialized")
        return result

    async def ping(self) -> Dict[str, Any]:
        return await self._request("ping")

    async def list_tools(self, *, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"domain": domain} if domain else {}
        result = await self._request("tools/list", params)
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise MCPError("tools/list 响应缺少 tools 数组")
        return [dict(tool) for tool in tools if isinstance(tool, dict)]

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"name": name, "arguments": dict(arguments or {})}
        if domain:
            params["domain"] = domain
        try:
            result = await self._request("tools/call", params)
        except (MCPError, httpx.HTTPError, OSError) as exc:
            return {"ok": False, "error": str(exc)}
        return self._tool_result(result)

    @staticmethod
    def _tool_result(result: Dict[str, Any]) -> Dict[str, Any]:
        structured = result.get("structuredContent")
        content = result.get("content") if isinstance(result.get("content"), list) else []
        texts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        if isinstance(structured, dict):
            payload = dict(structured)
        elif len(texts) == 1:
            try:
                parsed = json.loads(texts[0])
                payload = dict(parsed) if isinstance(parsed, dict) else {"data": parsed}
            except json.JSONDecodeError:
                payload = {"text": texts[0]}
        else:
            payload = {"content": content, "text": "\n".join(texts)}
        if result.get("isError"):
            error = payload.get("error") or payload.get("text") or "远程工具调用失败"
            payload.update(ok=False, error=str(error))
        else:
            payload.setdefault("ok", True)
        return payload

    async def list_resources(self, *, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"domain": domain} if domain else {}
        result = await self._request("resources/list", params)
        resources = result.get("resources")
        if not isinstance(resources, list):
            raise MCPError("resources/list 响应缺少 resources 数组")
        return [dict(item) for item in resources if isinstance(item, dict)]

    async def read_resource(self, uri: str) -> Dict[str, Any]:
        return await self._request("resources/read", {"uri": uri})

    async def to_tool_specs(self, prefix: str = "mcp_") -> List[ToolSpec]:
        """把远端工具发现结果转成可直接注册到底座的 ToolSpec。"""
        specs: List[ToolSpec] = []
        for tool in await self.list_tools():
            remote_name = str(tool.get("name") or "").strip()
            if not remote_name:
                continue

            async def handler(args: Dict[str, Any], name: str = remote_name) -> Dict[str, Any]:
                return await self.call_tool(name, args)

            specs.append(
                ToolSpec(
                    name=f"{prefix}{remote_name}",
                    description=str(tool.get("description") or remote_name),
                    parameters=tool.get("inputSchema") or {"type": "object"},
                    handler=handler,
                )
            )
        return specs

    async def aclose(self) -> None:
        async with self._stdio_lock:
            if self._closed:
                return
            self._closed = True
            if self._http is not None:
                await self._http.aclose()
                self._http = None
            await self._reset_process(graceful=True)
