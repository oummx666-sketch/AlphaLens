# -*- coding: utf-8 -*-
"""FastAPI 异步后端服务：SSE 流式问答、拖拽上传入库、多期财务看板、会话历史与 Trace 监控。"""
from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.core.config import PROJECT_ROOT

from .deps import AppContainer
from .schemas import ChatRequest, HealthResponse, UploadResponse

# DeepSeek 公开估算费率（仅作前端成本观测参考，单位：元/百万 token）
_EST_PROMPT_CNY_PER_M = 2.0
_EST_COMPLETION_CNY_PER_M = 8.0


def _safe_filename(name: str) -> str:
    base = Path(name or "uploaded.pdf").name
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip()
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


def _format_sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _estimate_cost_cny(prompt_tokens: int, completion_tokens: int) -> float:
    cost = (
        prompt_tokens / 1_000_000.0 * _EST_PROMPT_CNY_PER_M
        + completion_tokens / 1_000_000.0 * _EST_COMPLETION_CNY_PER_M
    )
    return round(cost, 5)


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    """FastAPI 应用工厂，允许测试注入独立容器而不触碰生产本地存储。"""
    owns_container = container is None
    state_holder: Dict[str, AppContainer] = {}
    if container is not None:
        state_holder["container"] = container

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if "container" not in state_holder:
            state_holder["container"] = AppContainer()
        try:
            yield
        finally:
            if owns_container and "container" in state_holder:
                await state_holder["container"].close()

    app = FastAPI(
        title="AlphaLens API",
        version="0.3.0",
        description="基于原生 Function Calling 与混合检索的多期财报智能分析平台",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _ctx() -> AppContainer:
        if "container" not in state_holder:
            state_holder["container"] = AppContainer()
        return state_holder["container"]

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        c = _ctx()
        st = c.sqlite_store.get_stats()
        return HealthResponse(
            status="ok",
            llm_model=c.settings.llm_model,
            embedding_provider=c.settings.embedding_provider,
            embedding_model=c.embedder.model_name,
            documents=st["documents"],
            searchable_chunks=st["searchable_chunks"],
            qdrant_points=c.vector_store.count(),
        )

    @app.get("/api/stats")
    async def get_stats() -> Dict[str, Any]:
        c = _ctx()
        st = c.sqlite_store.get_stats()
        traces = c.sqlite_store.list_traces(limit=500)
        sessions = c.sqlite_store.list_sessions(limit=500)
        ok_traces = [t for t in traces if t["status"] == "ok"]
        latencies = sorted(float(t["total_latency_ms"]) for t in traces)
        avg_ms = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
        p95_ms = (
            round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1)
            if latencies
            else 0.0
        )
        p_tokens = sum(int(t["prompt_tokens"]) for t in traces)
        c_tokens = sum(int(t["completion_tokens"]) for t in traces)
        return {
            "documents": st["documents"],
            "total_chunks": st["total_chunks"],
            "chunks_by_type": st["chunks_by_type"],
            "searchable_chunks": st["searchable_chunks"],
            "qdrant_points": c.vector_store.count(),
            "sessions": len(sessions),
            "traces_total": len(traces),
            "traces_success_rate": round(len(ok_traces) * 100.0 / len(traces), 1)
            if traces
            else 100.0,
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": p_tokens + c_tokens,
            "est_cost_cny": _estimate_cost_cny(p_tokens, c_tokens),
            "llm_model": c.settings.llm_model,
            "embedding_provider": c.settings.embedding_provider,
            "embedding_model": c.embedder.model_name,
        }

    # ---------- 1. SSE 流式多步 Agent 问答 ----------
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        c = _ctx()
        agent = c.build_agent(domain=req.domain, mode=req.mode)

        async def _event_generator() -> AsyncIterator[str]:
            try:
                async for ev in agent.run_stream(
                    req.question, session_id=req.session_id, domain=req.domain
                ):
                    etype = str(ev.get("event", "message"))
                    yield _format_sse(etype, ev)
            except Exception as exc:
                yield _format_sse(
                    "error",
                    {"event": "error", "message": f"{type(exc).__name__}: {exc}"},
                )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---------- 2. 会话列表与多轮消息历史 ----------
    @app.get("/api/sessions")
    async def list_sessions(limit: int = Query(default=30, ge=1, le=200)) -> Dict[str, Any]:
        c = _ctx()
        return {"sessions": c.sqlite_store.list_sessions(limit=limit)}

    @app.get("/api/sessions/{session_id}/messages")
    async def get_session_messages(session_id: str) -> Dict[str, Any]:
        c = _ctx()
        sess = c.sqlite_store.get_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="会话不存在")
        msgs = c.sqlite_store.get_messages(session_id)
        return {"session": sess, "messages": msgs}

    # ---------- 3. 文档知识库与拖拽上传增量入库 ----------
    @app.get("/api/documents")
    async def list_documents() -> Dict[str, Any]:
        c = _ctx()
        docs = c.sqlite_store.list_documents()
        return {"total": len(docs), "documents": docs}

    @app.post("/api/documents/upload", response_model=UploadResponse)
    async def upload_document(
        file: UploadFile = File(...),
        domain: str = Form(default="finance"),
        force: bool = Form(default=False),
        skip_structured: bool = Form(default=False),
    ) -> UploadResponse:
        if domain not in ("finance", "general"):
            raise HTTPException(status_code=400, detail="domain 仅支持 finance 或 general")
        raw_name = file.filename or "document.pdf"
        if not raw_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="仅支持上传 PDF 文件")

        c = _ctx()
        safe_name = _safe_filename(raw_name)
        dest_path = c.upload_dir / safe_name

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="上传文件为空")

        async with c.ingest_lock:
            dest_path.write_bytes(content)
            pipeline = c.build_pipeline(domain=domain)
            res = await pipeline.ingest_pdf(
                dest_path, force=force, skip_structured=skip_structured
            )
            if res.status in ("indexed", "updated"):
                c.retriever.refresh_bm25()

        return UploadResponse(
            doc_id=res.doc_id,
            file_name=res.file_name,
            status=res.status,
            sha256=res.sha256,
            total_pages=res.total_pages,
            total_chunks=res.total_chunks,
            searchable_chunks=res.searchable_chunks,
            elapsed_ms=res.elapsed_ms,
            metadata=res.metadata,
            plugin_result=res.plugin_result,
        )

    # ---------- 4. 多期财务指标对比看板（严格 NULL 隔离，现场算净利率） ----------
    @app.get("/api/finance/metrics")
    async def get_finance_metrics(
        period: Optional[str] = Query(default=None, description="按报告期过滤，如 2026Q3 或 2025A"),
    ) -> Dict[str, Any]:
        c = _ctx()
        periods_rows = c.sqlite_store.conn.execute(
            "SELECT DISTINCT period FROM financial_metrics ORDER BY period DESC"
        ).fetchall()
        periods = [r["period"] for r in periods_rows]

        if period and period != "ALL":
            rows = c.sqlite_store.conn.execute(
                """
                SELECT stock_code, period, company_name, report_type,
                       revenue_yi, revenue_yoy, net_profit_yi, net_profit_yoy,
                       deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps,
                       extraction_source, updated_at
                FROM financial_metrics
                WHERE period = ?
                ORDER BY revenue_yi DESC NULLS LAST
                """,
                (period,),
            ).fetchall()
        else:
            rows = c.sqlite_store.conn.execute(
                """
                SELECT stock_code, period, company_name, report_type,
                       revenue_yi, revenue_yoy, net_profit_yi, net_profit_yoy,
                       deducted_profit_yi, cashflow_yi, total_assets_yi, roe, eps,
                       extraction_source, updated_at
                FROM financial_metrics
                ORDER BY period DESC, revenue_yi DESC NULLS LAST
                """
            ).fetchall()

        items: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            rev = d.get("revenue_yi")
            np_ = d.get("net_profit_yi")
            # 严格 NULL 隔离：绝不用 COALESCE(..., 0)，任一为 None 或营收 <= 0 时净利率保持 None
            if rev is not None and np_ is not None and rev > 0:
                d["net_margin_pct"] = round(np_ * 100.0 / rev, 2)
            else:
                d["net_margin_pct"] = None
            items.append(d)

        return {
            "periods": periods,
            "active_period": period or "ALL",
            "total": len(items),
            "items": items,
        }

    # ---------- 5. Trace 可观测性监控 ----------
    @app.get("/api/traces")
    async def list_traces(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
        c = _ctx()
        traces = c.sqlite_store.list_traces(limit=limit)
        for t in traces:
            t["est_cost_cny"] = _estimate_cost_cny(
                int(t["prompt_tokens"]), int(t["completion_tokens"])
            )
        return {"total": len(traces), "traces": traces}

    # ---------- 6. 静态前端托管 ----------
    web_dir = PROJECT_ROOT / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(str(web_dir / "index.html"))

    return app


app = create_app()
