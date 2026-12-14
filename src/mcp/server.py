# -*- coding: utf-8 -*-
"""AlphaLens 原生 MCP Server：JSON-RPC 2.0、stdio 与 Streamable HTTP 双传输。

仅依赖标准库与仓库已有 FastAPI；所有工具均通过现有 ToolRegistry 执行，
并在 MCP 边界再次校验领域隔离，避免 general 域的全库默认行为造成越权。
"""
from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from src.api.deps import AppContainer
from src.core.agent import ToolRegistry

MCP_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2024-11-05",
    "2025-03-26",
    MCP_PROTOCOL_VERSION,
)
SERVER_INFO = {"name": "alphalens", "version": "0.8.0"}

_CONTAINER: Optional[AppContainer] = None


def _default_container() -> AppContainer:
    """stdio 模式惰性创建进程级容器，导入模块时不触碰生产存储。"""
    global _CONTAINER
    if _CONTAINER is None:
        _CONTAINER = AppContainer()
    return _CONTAINER


class _RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _invalid_params(message: str, data: Any = None) -> _RPCError:
    return _RPCError(-32602, message, data)


def _document_uri(domain: str, doc_id: str) -> str:
    return (
        f"alphalens://domains/{quote(domain, safe='')}"
        f"/documents/{quote(doc_id, safe='')}"
    )


def _public_document(doc: Dict[str, Any]) -> Dict[str, Any]:
    """资源响应不暴露本机 source_path 等无关内部字段。"""
    return {
        "doc_id": doc["doc_id"],
        "domain": doc.get("domain") or "general",
        "file_name": doc.get("file_name"),
        "total_pages": doc.get("total_pages"),
        "chunk_count": doc.get("chunk_count"),
        "metadata": doc.get("metadata") or {},
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
    }


def _clean_tool_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in result.items() if not str(k).startswith("_")}


class AlphaLensMCPServer:
    """无状态 JSON-RPC 处理器；容器生命周期由 HTTP 宿主或 stdio 入口管理。"""

    def __init__(self, get_container: Callable[[], AppContainer]) -> None:
        self._get_container = get_container

    def capabilities(self) -> Dict[str, Any]:
        return {
            "tools": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
        }

    def info(self) -> Dict[str, Any]:
        return {
            "serverInfo": SERVER_INFO,
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "supportedProtocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "capabilities": self.capabilities(),
            "transports": {"stdio": "python -m src.mcp", "http": "/mcp"},
        }

    async def handle_raw(self, raw: str | bytes) -> Optional[Dict[str, Any]]:
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return self._error_response(None, -32700, "Parse error", str(exc))
        return await self.handle_message(payload)

    async def handle_message(self, payload: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(payload, dict):
            return self._error_response(None, -32600, "Invalid Request")

        request_id = payload.get("id")
        has_id = "id" in payload
        if has_id and request_id is not None and (
            isinstance(request_id, bool) or not isinstance(request_id, (str, int))
        ):
            return self._error_response(None, -32600, "Invalid Request")
        if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            return self._error_response(
                request_id if has_id else None, -32600, "Invalid Request"
            )

        params = payload.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if not has_id:
                return None
            return self._error_response(request_id, -32602, "Invalid params")

        method = payload["method"]
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "notifications/initialized":
                result = None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = await self._tools_list(params)
            elif method == "tools/call":
                result = await self._tools_call(params)
            elif method == "resources/list":
                result = await self._resources_list(params)
            elif method == "resources/read":
                result = await self._resources_read(params)
            else:
                raise _RPCError(-32601, f"Method not found: {method}")
        except _RPCError as exc:
            if not has_id:
                return None
            return self._error_response(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            if not has_id:
                return None
            return self._error_response(
                request_id,
                -32603,
                "Internal error",
                f"{type(exc).__name__}: {exc}",
            )

        # JSON-RPC notification（无 id）绝不能产生响应。
        if not has_id or method == "notifications/initialized":
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error_response(
        request_id: Any, code: int, message: str, data: Any = None
    ) -> Dict[str, Any]:
        error: Dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": request_id, "error": error}

    def _initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        requested = params.get("protocolVersion")
        if requested is not None and not isinstance(requested, str):
            raise _invalid_params("protocolVersion 必须为字符串")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": self.capabilities(),
            "serverInfo": SERVER_INFO,
            "instructions": (
                "AlphaLens 多领域只读文档工具。默认工具名属于 general 域；"
                "其他域使用 '<domain>__<tool>'，或在 tools/list 与 tools/call 的 params 中传 domain。"
                "文档资源 URI 可附加 ?start_page=1&end_page=2 读取整页内容。"
            ),
        }

    def _container_and_domain(self, raw_domain: Any = None) -> Tuple[AppContainer, str]:
        container = self._get_container()
        domain = "general" if raw_domain in (None, "") else raw_domain
        if not isinstance(domain, str):
            raise _invalid_params("domain 必须为字符串")
        domain = domain.strip().lower()
        try:
            container.get_plugin(domain)
        except ValueError as exc:
            raise _invalid_params(str(exc)) from exc
        return container, domain

    @staticmethod
    def _registry_for(container: AppContainer, domain: str) -> ToolRegistry:
        """复用 AppContainer 的只读插件装配与强制域隔离边界（严禁暴露写记忆工具，绝不先截断再按域裁剪）。"""
        return container.build_agent(
            domain=domain,
            include_memory_tools=False,
            strict_domain_isolation=True,
        ).tool_registry

    async def _tools_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        container, selected = self._container_and_domain(params.get("domain"))
        explicit_domain = params.get("domain") not in (None, "")
        domains = [selected] if explicit_domain else list(container.plugins.keys())
        if not explicit_domain and "general" in domains:
            domains.remove("general")
            domains.insert(0, "general")

        tools: List[Dict[str, Any]] = []
        for domain in domains:
            plugin = container.get_plugin(domain)
            registry = await asyncio.to_thread(self._registry_for, container, domain)
            for item in registry.to_openai_tools():
                function = item["function"]
                original_name = str(function["name"])
                # 默认视图：通用工具保持原名，其他域加前缀防止 python_calculator 等重名。
                exposed_name = (
                    original_name
                    if explicit_domain or domain == "general"
                    else f"{domain}__{original_name}"
                )
                tools.append(
                    {
                        "name": exposed_name,
                        "description": f"[{plugin.description}] {function.get('description', '')}",
                        "inputSchema": function.get("parameters") or {"type": "object"},
                        "_meta": {
                            "alphalens/domain": domain,
                            "alphalens/toolName": original_name,
                        },
                    }
                )
        return {"tools": tools}

    def _resolve_tool(
        self, container: AppContainer, name: str, explicit_domain: Any
    ) -> Tuple[str, str, ToolRegistry]:
        if not name:
            raise _invalid_params("tools/call 的 name 不能为空")
        prefix: Optional[str] = None
        original_name = name
        if "__" in name:
            prefix, original_name = name.split("__", 1)
            if not prefix or not original_name:
                raise _invalid_params(f"非法领域工具名: {name}")

        raw_domain = explicit_domain if explicit_domain not in (None, "") else prefix
        _, domain = self._container_and_domain(raw_domain)
        if prefix is not None and prefix.strip().lower() != domain:
            raise _invalid_params(
                f"工具名领域前缀 '{prefix}' 与显式 domain '{domain}' 不一致"
            )
        registry = self._registry_for(container, domain)
        if registry.get(original_name) is None:
            raise _invalid_params(
                f"领域 '{domain}' 中不存在工具 '{original_name}'",
                {"availableTools": registry.list_names()},
            )
        return domain, original_name, registry

    @staticmethod
    def _assert_document_domain(
        container: AppContainer, domain: str, doc_id: str
    ) -> Dict[str, Any]:
        doc = container.sqlite_store.get_document_by_id(doc_id)
        if not doc or doc.get("status") != "indexed":
            raise _invalid_params(f"未找到已索引文档: {doc_id}")
        actual = str(doc.get("domain") or "general")
        if actual != domain:
            raise _invalid_params(
                f"越权拦截：文档 {doc_id} 属于 '{actual}'，当前工具域为 '{domain}'"
            )
        return doc

    def _enforce_result_domain(
        self,
        container: AppContainer,
        domain: str,
        tool_name: str,
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """general 核心工具默认面向全库；MCP 域视图必须裁剪为本域结果。"""
        if not result.get("ok", True):
            return result
        if tool_name == "list_documents" and isinstance(result.get("documents"), list):
            allowed = {
                str(d["doc_id"])
                for d in container.sqlite_store.list_documents(
                    only_indexed=True, domain=domain
                )
            }
            result["documents"] = [
                d for d in result["documents"] if str(d.get("doc_id")) in allowed
            ]
            result["total"] = len(allowed)
            result["domain"] = domain
        elif tool_name == "rag_search":
            allowed = {
                str(d["doc_id"])
                for d in container.sqlite_store.list_documents(
                    only_indexed=True, domain=domain
                )
            }
            for key in ("snippets", "sources", "_sources"):
                if isinstance(result.get(key), list):
                    result[key] = [
                        hit for hit in result[key] if str(hit.get("doc_id")) in allowed
                    ]
            if isinstance(result.get("snippets"), list):
                result["count"] = len(result["snippets"])
            result["domain"] = domain
        return result

    async def _tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise _invalid_params("tools/call 需要字符串 name")
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise _invalid_params("tools/call 的 arguments 必须为 JSON 对象")
        arguments = dict(arguments)
        # 同时兼容 params.domain 与 arguments.domain；后者不会传入原工具。
        argument_domain = arguments.pop("domain", None)
        explicit_domain = params.get("domain", argument_domain)
        if (
            params.get("domain") not in (None, "")
            and argument_domain not in (None, "")
            and params["domain"] != argument_domain
        ):
            raise _invalid_params("params.domain 与 arguments.domain 不一致")

        container = self._get_container()
        domain, tool_name, registry = await asyncio.to_thread(
            self._resolve_tool, container, name, explicit_domain
        )
        if tool_name == "read_page":
            doc_id = str(arguments.get("doc_id") or "").strip()
            if not doc_id:
                raise _invalid_params("read_page 需要 doc_id")
            await asyncio.to_thread(
                self._assert_document_domain, container, domain, doc_id
            )

        result, latency_ms = await registry.execute(tool_name, arguments)
        result = await asyncio.to_thread(
            self._enforce_result_domain, container, domain, tool_name, result
        )
        public_result = _clean_tool_result(result)
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(public_result, ensure_ascii=False),
                }
            ],
            "structuredContent": public_result,
            "isError": not bool(public_result.get("ok", True)),
            "_meta": {"alphalens/domain": domain, "latencyMs": latency_ms},
        }

    async def _resources_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_domain = params.get("domain")
        container, selected = self._container_and_domain(raw_domain)
        docs = await asyncio.to_thread(
            container.sqlite_store.list_documents,
            only_indexed=True,
            domain=selected if raw_domain not in (None, "") else None,
        )
        resources: List[Dict[str, Any]] = []
        for doc in docs:
            domain = str(doc.get("domain") or "general")
            if domain not in container.plugins:
                continue
            metadata = doc.get("metadata") or {}
            label = str(
                metadata.get("doc_label") or doc.get("file_name") or doc["doc_id"]
            )
            uri = _document_uri(domain, str(doc["doc_id"]))
            resources.append(
                {
                    "uri": uri,
                    "name": label,
                    "title": label,
                    "description": (
                        f"{domain} 域已索引文档，共 {doc.get('total_pages', 0)} 页；"
                        "默认读取摘要，URI 查询参数可读取整页正文。"
                    ),
                    "mimeType": "application/json",
                    "_meta": {
                        "alphalens/domain": domain,
                        "alphalens/docId": doc["doc_id"],
                    },
                }
            )
        return {"resources": resources}

    @staticmethod
    def _parse_document_uri(uri: str) -> Tuple[str, str, Dict[str, List[str]]]:
        try:
            parsed = urlsplit(uri)
            parts = parsed.path.strip("/").split("/")
            if (
                parsed.scheme != "alphalens"
                or parsed.netloc != "domains"
                or len(parts) != 3
                or parts[1] != "documents"
            ):
                raise ValueError
            domain = unquote(parts[0]).strip().lower()
            doc_id = unquote(parts[2]).strip()
            if not domain or not doc_id:
                raise ValueError
            return domain, doc_id, parse_qs(parsed.query, keep_blank_values=True)
        except (ValueError, UnicodeError) as exc:
            raise _invalid_params(
                "非法资源 URI，应为 alphalens://domains/{domain}/documents/{doc_id}"
            ) from exc

    @staticmethod
    def _page_arguments(query: Dict[str, List[str]]) -> Optional[Dict[str, int]]:
        if "start_page" not in query and "end_page" not in query:
            return None
        try:
            start = int(query.get("start_page", ["1"])[0])
            end = int(query.get("end_page", [str(start)])[0])
        except (TypeError, ValueError) as exc:
            raise _invalid_params("start_page 与 end_page 必须为正整数") from exc
        if start < 1 or end < start:
            raise _invalid_params("start_page 与 end_page 必须为正整数且 end_page >= start_page")
        return {"start_page": start, "end_page": end}

    async def _resources_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise _invalid_params("resources/read 需要字符串 uri")
        domain, doc_id, query = self._parse_document_uri(uri)
        container, _ = self._container_and_domain(domain)
        doc = await asyncio.to_thread(
            self._assert_document_domain, container, domain, doc_id
        )
        public_doc = _public_document(doc)
        metadata = public_doc["metadata"]
        payload: Dict[str, Any] = {
            "document": public_doc,
            "summary": metadata.get("summary")
            or metadata.get("doc_label")
            or public_doc["file_name"],
        }

        page_args = self._page_arguments(query)
        if page_args is not None:
            registry = await asyncio.to_thread(self._registry_for, container, domain)
            result, _ = await registry.execute(
                "read_page", {"doc_id": doc_id, **page_args}
            )
            if not result.get("ok", True):
                raise _invalid_params(str(result.get("error") or "读取页内容失败"))
            payload["page_content"] = _clean_tool_result(result)

        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, ensure_ascii=False),
                }
            ]
        }


def create_mcp_router(get_container: Callable[[], AppContainer]) -> APIRouter:
    """导出由 src/api/server.py 统一挂载的 Streamable HTTP 路由器。"""
    router = APIRouter(tags=["MCP"])
    server = AlphaLensMCPServer(get_container)

    @router.post("/mcp", response_model=None)
    async def mcp_endpoint(request: Request) -> Response:
        raw = await request.body()
        result = await server.handle_raw(raw)
        if result is None:
            return Response(status_code=202)
        return JSONResponse(result)

    @router.get("/mcp/info", response_model=None)
    async def mcp_info() -> Dict[str, Any]:
        return server.info()

    return router


async def run_stdio_server(
    get_container: Optional[Callable[[], AppContainer]] = None,
) -> None:
    """按行读取/写入 JSON-RPC；stdout 只承载协议消息，日志只写 stderr。"""
    owns_container = get_container is None
    getter = get_container or _default_container
    server = AlphaLensMCPServer(getter)
    reader = sys.stdin.buffer
    writer = sys.stdout.buffer

    def _write(data: bytes) -> None:
        writer.write(data)
        writer.flush()

    try:
        while True:
            line = await asyncio.to_thread(reader.readline)
            if not line:
                break
            if not line.strip():
                continue
            try:
                response = await server.handle_raw(line)
                if response is not None:
                    data = (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
                    await asyncio.to_thread(_write, data)
            except Exception as exc:  # 最后一道防线仍不得污染 stdout
                print(f"MCP stdio error: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        if owns_container and _CONTAINER is not None:
            await _CONTAINER.close()
