# -*- coding: utf-8 -*-
"""通用 Tool Registry 与底座内置工具（100% 领域无关，领域提示与路由由插件动态注入）。"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional

from src.core.retrieval import HybridRetriever, RetrievalMode
from src.core.storage import SQLiteStore

if TYPE_CHECKING:
    from src.core.domain import DomainPlugin

ToolHandler = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]


@dataclass
class ToolSpec:
    """OpenAI Function Calling 标准工具规范。"""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: ToolHandler

    def to_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """统一管理工具注册、Schema 导出与安全异常隔离执行。"""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec) -> None:
        self._tools[tool.name] = tool

    def register_many(self, tools: List[ToolSpec]) -> None:
        for t in tools:
            self.register(t)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        return [t.to_openai_tool() for t in self._tools.values()]

    async def execute(
        self, name: str, raw_arguments: str | Dict[str, Any], timeout: float = 45.0
    ) -> tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        spec = self._tools.get(name)
        if spec is None:
            return (
                {"ok": False, "error": f"未知工具 '{name}'，可用工具: {self.list_names()}"},
                round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return (
                    {"ok": False, "error": f"工具参数不是合法 JSON: {exc}"},
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
        else:
            args = dict(raw_arguments or {})

        if not isinstance(args, dict):
            return (
                {"ok": False, "error": "工具参数必须为 JSON 对象"},
                round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            result = await asyncio.wait_for(spec.handler(args), timeout=timeout)
            if not isinstance(result, dict):
                result = {"ok": True, "data": result}
            result.setdefault("ok", True)
        except asyncio.TimeoutError:
            result = {"ok": False, "error": f"工具 '{name}' 执行超时（>{timeout}s）"}
        except Exception as exc:
            result = {"ok": False, "error": f"工具 '{name}' 执行异常: {type(exc).__name__}: {exc}"}

        return result, round((time.perf_counter() - t0) * 1000.0, 2)


def build_core_tools(
    *,
    sqlite_store: SQLiteStore,
    hybrid_retriever: HybridRetriever,
    default_mode: RetrievalMode = "hybrid",
    plugin: Optional["DomainPlugin"] = None,
) -> List[ToolSpec]:
    """构建通用底座自带的两个核心工具：rag_search 与 list_documents。"""
    filter_hint = (
        plugin.get_filter_hint()
        if plugin is not None
        else '可选元数据精确过滤条件字典，例如 {"doc_label": "示例文档"}'
    )
    list_docs_hint = (
        plugin.get_list_documents_hint()
        if plugin is not None
        else "列出当前知识库中所有已入库的文档清单、页数和元数据，用于确认数据覆盖范围。"
    )

    # 非 general 业务领域强制绑定 domain 隔离，防止同库多领域串库
    domain_scope: Optional[str] = (
        plugin.name
        if (plugin is not None and plugin.name and plugin.name != "general")
        else None
    )

    async def _handle_rag_search(args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "query 参数不能为空"}
        top_k = max(1, min(int(args.get("top_k", 5)), 12))
        filters = args.get("filters")
        if filters is not None and not isinstance(filters, dict):
            return {"ok": False, "error": "filters 必须为对象（键值对字典）"}
        # 剥离调用方可能传入的 domain 键，避免被覆盖或绕过强隔离
        explicit_biz_filters = {
            k: v
            for k, v in (filters or {}).items()
            if v not in (None, "") and k != "domain"
        }

        # 若调用方未显式传业务 filters，由当前领域插件尝试确定性推导过滤条件
        auto_filters: Dict[str, Any] = {}
        if not explicit_biz_filters and plugin is not None:
            try:
                raw_auto = plugin.extract_query_filters(query, sqlite_store) or {}
                auto_filters = {
                    k: v
                    for k, v in raw_auto.items()
                    if v not in (None, "") and k != "domain"
                }
            except Exception:
                auto_filters = {}

        biz_filters = explicit_biz_filters or auto_filters
        effective_filters: Dict[str, Any] = dict(biz_filters)
        if domain_scope:
            effective_filters["domain"] = domain_scope

        mode = args.get("mode") or default_mode
        if mode not in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            mode = default_mode

        hits = await asyncio.to_thread(
            hybrid_retriever.search,
            query,
            top_k=top_k,
            filters=effective_filters or None,
            mode=mode,
            expand_parent=True,
        )

        # 严格兑现降级策略：当带业务过滤条件检索零命中时，仅放宽业务过滤键，严守 domain 强隔离
        filter_fallback = False
        dropped_filters: Dict[str, Any] = {}
        if not hits and biz_filters:
            dropped_filters = dict(biz_filters)
            effective_filters = {"domain": domain_scope} if domain_scope else {}
            filter_fallback = True
            hits = await asyncio.to_thread(
                hybrid_retriever.search,
                query,
                top_k=top_k,
                filters=effective_filters or None,
                mode=mode,
                expand_parent=True,
            )

        snippets: List[Dict[str, Any]] = []
        sources: List[Dict[str, Any]] = []
        for idx, h in enumerate(hits, 1):
            label = h.metadata.get("doc_label") or h.metadata.get("file_name") or h.doc_id
            snippets.append(
                {
                    "rank": idx,
                    "source": label,
                    "page": h.page_num,
                    "chunk_type": h.chunk_type,
                    "score": round(h.score, 4),
                    "text": h.text[:2200],
                }
            )
            sources.append(
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "source": label,
                    "page": h.page_num,
                    "chunk_type": h.chunk_type,
                    "score": round(h.score, 4),
                    "preview": h.text.replace("\n", " ")[:240],
                    "metadata": h.metadata,
                }
            )

        res: Dict[str, Any] = {
            "ok": True,
            "query": query,
            "filters": effective_filters,
            "auto_filters_applied": bool(
                auto_filters and not explicit_biz_filters and not filter_fallback
            ),
            "filter_fallback": filter_fallback,
            "mode": mode,
            "rerank_degraded": any(getattr(h, "rerank_degraded", False) for h in hits),
            "count": len(snippets),
            "snippets": snippets,
            "_sources": sources,
        }
        if filter_fallback:
            res["dropped_filters"] = dropped_filters
            scope_desc = f"当前领域（{domain_scope}）" if domain_scope else "全库"
            res["fallback_note"] = (
                f"过滤条件 {dropped_filters} 下未命中任何片段，已自动放宽业务过滤在{scope_desc}重检，"
                "请仔细核对返回来源是否与提问目标一致。"
            )
        return res

    async def _handle_list_documents(args: Dict[str, Any]) -> Dict[str, Any]:
        docs = sqlite_store.list_documents(only_indexed=True, domain=domain_scope)
        limit = max(1, min(int(args.get("limit", 100)), 200))
        items: List[Dict[str, Any]] = []
        for d in docs[:limit]:
            raw_meta = d.get("metadata") or {}
            compact_meta = {
                k: v
                for k, v in raw_meta.items()
                if k not in ("domain", "doc_label") and v not in (None, "", [], {})
            }
            item: Dict[str, Any] = {
                "doc_id": d["doc_id"],
                "doc_label": raw_meta.get("doc_label") or d["file_name"],
                "pages": d["total_pages"],
            }
            if not domain_scope:
                item["domain"] = d["domain"]
            if compact_meta:
                item["meta"] = compact_meta
            items.append(item)
        out: Dict[str, Any] = {"ok": True, "total": len(docs), "documents": items}
        if domain_scope:
            out["domain"] = domain_scope
        return out

    return [
        ToolSpec(
            name="rag_search",
            description=(
                "在已入库文档知识库中执行混合检索（Dense 向量 + BM25 关键词 + RRF 融合 + 父块上下文扩展），"
                "返回带页码与来源标签的原文及完整表格片段。适用于查询文档正文事实、条款说明、表格细节与附注等。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "简洁明确的检索关键词或完整问题",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回片段条数，默认 5，最大 12",
                        "default": 5,
                    },
                    "filters": {
                        "type": "object",
                        "description": filter_hint,
                    },
                },
                "required": ["query"],
            },
            handler=_handle_rag_search,
        ),
        ToolSpec(
            name="list_documents",
            description=list_docs_hint,
            parameters={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "最多返回的文档数量，默认 100",
                        "default": 100,
                    }
                },
            },
            handler=_handle_list_documents,
        ),
    ]
