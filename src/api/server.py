# -*- coding: utf-8 -*-
"""FastAPI 异步后端服务：真流式 SSE 问答、非阻塞上传与后台任务、插件动态路由与 Trace 监控。"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set, TypeVar

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from src.core.agent import DeepResearchWorkflow, inspect_user_input
from src.core.config import PROJECT_ROOT, get_settings
from src.domains.registry import create_default_plugins
from src.mcp import create_mcp_router

from .deps import AppContainer, mark_ingest_job_active, unmark_ingest_job_active
from .schemas import (
    AsyncUploadResponse,
    ChatRequest,
    HealthResponse,
    MemoryCreateRequest,
    ResearchResumeRequest,
    ResearchStartRequest,
    UploadResponse,
)

# DeepSeek 公开估算费率（仅作前端成本观测参考，单位：元/百万 token）
_EST_PROMPT_CNY_PER_M = 2.0
_EST_COMPLETION_CNY_PER_M = 8.0

T = TypeVar("T")


class HealthResponseWithBreaker(HealthResponse):
    """向前兼容的健康检查响应：只在原字段基础上追加熔断器快照（不改、不删任何旧字段）。"""

    llm_circuit_breaker: Dict[str, Any] = Field(default_factory=dict)


async def _offload(
    c: AppContainer, func: Callable[..., T], /, *args: Any, **kwargs: Any
) -> T:
    """把同步阻塞调用（SQLite 查询、Qdrant 往返、磁盘写）下沉线程池，并受容器级信号量保护。

    FastAPI 的 async 路由若直接调用同步阻塞函数，会独占事件循环导致所有并发请求排队；
    统一经 asyncio.to_thread 下沉后，事件循环只做调度，p95 卡顿随之消失。
    """
    async with c.io_semaphore:
        return await asyncio.to_thread(func, *args, **kwargs)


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


async def _save_upload_with_limit(
    file: UploadFile, dest_path: Path, max_bytes: int
) -> int:
    """流式分块落盘并严格执行体积上限，避免超大上传把整个文件读爆内存。

    读 socket 用 await，写磁盘用 asyncio.to_thread：大文件落盘不会卡住事件循环。
    """
    await asyncio.to_thread(dest_path.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + f".{uuid.uuid4().hex[:8]}.part")
    total = 0
    out: Optional[Any] = None
    try:
        out = await asyncio.to_thread(open, tmp_path, "wb")
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"上传文件超过上限（最大允许 {max_bytes // (1024 * 1024)} MB）",
                )
            await asyncio.to_thread(out.write, chunk)
        await asyncio.to_thread(out.close)
        out = None
        if total == 0:
            raise HTTPException(status_code=400, detail="上传文件为空")
        await asyncio.to_thread(tmp_path.replace, dest_path)
        return total
    except Exception:
        if out is not None:
            try:
                await asyncio.to_thread(out.close)
            except Exception:
                pass
        if await asyncio.to_thread(tmp_path.exists):
            try:
                await asyncio.to_thread(tmp_path.unlink)
            except OSError:
                pass
        raise


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    """FastAPI 应用工厂，允许测试注入独立容器与自定义插件而不触碰生产本地存储。"""
    owns_container = container is None
    state_holder: Dict[str, AppContainer] = {}
    bg_tasks: Set[asyncio.Task[Any]] = set()
    if container is not None:
        state_holder["container"] = container

    base_settings = container.settings if container is not None else get_settings()
    raw_origins = [
        o.strip() for o in (base_settings.cors_origins or "").split(",") if o.strip()
    ]
    allow_all = "*" in raw_origins or not raw_origins

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if "container" not in state_holder:
            state_holder["container"] = AppContainer()
        try:
            yield
        finally:
            for t in list(bg_tasks):
                t.cancel()
            if owns_container and "container" in state_holder:
                await state_holder["container"].close()

    app = FastAPI(
        title="AlphaLens API",
        version="0.5.0",
        description="基于原生 Function Calling 与混合检索的可插拔文档智能分析平台",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else raw_origins,
        allow_credentials=False if allow_all else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _ctx() -> AppContainer:
        if "container" not in state_holder:
            state_holder["container"] = AppContainer()
        return state_holder["container"]

    @app.get("/api/health", response_model=HealthResponseWithBreaker)
    async def health() -> HealthResponseWithBreaker:
        c = _ctx()
        st = await _offload(c, c.sqlite_store.get_stats)
        return HealthResponseWithBreaker(
            status="ok",
            llm_model=c.settings.llm_model,
            embedding_provider=c.settings.embedding_provider,
            embedding_model=c.embedder.model_name,
            documents=st["documents"],
            searchable_chunks=st["searchable_chunks"],
            qdrant_points=await _offload(c, c.vector_store.count),
            plugins=list(c.plugins.keys()),
            llm_circuit_breaker=c.llm_circuit_breaker_snapshot(),
        )

    @app.get("/api/plugins")
    async def list_plugins() -> Dict[str, Any]:
        c = _ctx()
        all_indexed = await _offload(c, c.sqlite_store.list_documents, only_indexed=True)
        counts_by_domain: Dict[str, int] = {}
        for d in all_indexed:
            dom = str(d.get("domain") or "general")
            counts_by_domain[dom] = counts_by_domain.get(dom, 0) + 1
        return {
            "plugins": [
                {
                    "name": p.name,
                    "description": p.description,
                    "doc_count": len(all_indexed)
                    if p.name == "general"
                    else counts_by_domain.get(p.name, 0),
                }
                for p in c.plugins.values()
            ]
        }

    @app.get("/api/stats")
    async def get_stats() -> Dict[str, Any]:
        c = _ctx()
        st = await _offload(c, c.sqlite_store.get_stats)
        traces = await _offload(c, c.sqlite_store.list_traces, limit=500)
        sessions = await _offload(c, c.sqlite_store.list_sessions, limit=500)
        ok_traces = [t for t in traces if t["status"] == "ok"]
        latencies = sorted(float(t["total_latency_ms"]) for t in traces)
        ttfts = sorted(
            float(t.get("ttft_ms") or 0.0)
            for t in ok_traces
            if float(t.get("ttft_ms") or 0.0) > 0
        )
        avg_ms = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
        p95_ms = (
            round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1)
            if latencies
            else 0.0
        )
        avg_ttft = round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0
        p95_ttft = (
            round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 1)
            if ttfts
            else 0.0
        )
        p_tokens = sum(int(t["prompt_tokens"]) for t in traces)
        c_tokens = sum(int(t["completion_tokens"]) for t in traces)
        grounding_rates = [
            float((t.get("grounding") or {}).get("unsupported_rate", 0.0))
            for t in ok_traces
            if int((t.get("grounding") or {}).get("total_numbers", 0)) > 0
        ]
        avg_unsupported_rate = (
            round(sum(grounding_rates) / len(grounding_rates), 4)
            if grounding_rates
            else 0.0
        )
        qdrant_points = await _offload(c, c.vector_store.count)
        return {
            "documents": st["documents"],
            "total_chunks": st["total_chunks"],
            "chunks_by_type": st["chunks_by_type"],
            "searchable_chunks": st["searchable_chunks"],
            "qdrant_points": qdrant_points,
            "sessions": len(sessions),
            "traces_total": len(traces),
            "traces_success_rate": round(len(ok_traces) * 100.0 / len(traces), 1)
            if traces
            else 100.0,
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
            "avg_ttft_ms": avg_ttft,
            "p95_ttft_ms": p95_ttft,
            "avg_unsupported_number_rate": avg_unsupported_rate,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": p_tokens + c_tokens,
            "est_cost_cny": _estimate_cost_cny(p_tokens, c_tokens),
            "llm_model": c.settings.llm_model,
            "embedding_provider": c.settings.embedding_provider,
            "embedding_model": c.embedder.model_name,
            "llm_circuit_breaker": c.llm_circuit_breaker_snapshot(),
        }

    # ---------- 1. 真流式 SSE 多步 Agent 问答 ----------
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        c = _ctx()
        if req.domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{req.domain}'，可用插件: {list(c.plugins.keys())}",
            )
        if req.session_id and req.session_id.strip():
            sid = req.session_id.strip()
            try:
                await _offload(
                    c,
                    c.sqlite_store.ensure_session,
                    sid,
                    title=req.question[:60],
                    domain=req.domain,
                )
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        agent = await asyncio.to_thread(c.build_agent, domain=req.domain, mode=req.mode)

        async def _event_generator() -> AsyncIterator[str]:
            emitted_error = False
            sess_key = (req.session_id or "").strip()
            sess_lock = c.get_session_lock(sess_key) if sess_key else None
            # 整轮问答受并发信号量保护；同 session_id 额外串行防止交错打乱问答顺序
            async with c.chat_semaphore:
                try:
                    if sess_lock is not None:
                        async with sess_lock:
                            async for ev in agent.run_stream(
                                req.question, session_id=req.session_id, domain=req.domain
                            ):
                                etype = str(ev.get("event", "message"))
                                if etype == "error":
                                    emitted_error = True
                                yield _format_sse(etype, ev)
                    else:
                        async for ev in agent.run_stream(
                            req.question, session_id=req.session_id, domain=req.domain
                        ):
                            etype = str(ev.get("event", "message"))
                            if etype == "error":
                                emitted_error = True
                            yield _format_sse(etype, ev)
                except Exception as exc:
                    if not emitted_error:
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
    async def list_sessions(
        limit: int = Query(default=30, ge=1, le=200),
        domain: Optional[str] = Query(default=None, description="可选按领域工作区过滤会话"),
    ) -> Dict[str, Any]:
        c = _ctx()
        dom = (domain or "").strip().lower() or None
        if dom == "all":
            dom = None
        return {
            "sessions": await _offload(
                c, c.sqlite_store.list_sessions, limit=limit, domain=dom
            )
        }

    @app.get("/api/sessions/{session_id}/messages")
    async def get_session_messages(session_id: str) -> Dict[str, Any]:
        c = _ctx()
        sess = await _offload(c, c.sqlite_store.get_session, session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="会话不存在")
        msgs = await _offload(c, c.sqlite_store.get_messages, session_id)
        return {"session": sess, "messages": msgs}

    # ---------- 3. 文档知识库与非阻塞增量入库（支持同步等待与后台任务两种模式） ----------
    @app.get("/api/documents")
    async def list_documents(
        include_failed: bool = Query(default=False, description="是否包含失败或入库中文档"),
        domain: Optional[str] = Query(default=None, description="可选按领域插件名称过滤"),
    ) -> Dict[str, Any]:
        c = _ctx()
        dom = (domain or "").strip().lower() or None
        if dom == "all":
            dom = None
        docs = await _offload(
            c, c.sqlite_store.list_documents, only_indexed=not include_failed, domain=dom
        )
        return {"total": len(docs), "domain": dom or "all", "documents": docs}

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> Dict[str, Any]:
        """显式删除文档：级联清理领域业务表、Qdrant 向量点、SQLite 文档/分块与内存 BM25 索引。"""
        c = _ctx()
        deleted = await c.delete_document(doc_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
        return {
            "ok": True,
            "doc_id": doc_id,
            "domain": deleted["domain"],
            "file_name": deleted["file_name"],
        }

    def _is_upload_dir_referenced(c: AppContainer, target_dir: Path) -> bool:
        """核对 SQLite 中是否仍有任意文档记录（含 failed/indexing/indexed）指向 target_dir 下文件；异常时保守返回 True。"""
        try:
            resolved_dir = target_dir.resolve()
            docs = c.sqlite_store.list_documents(only_indexed=False)
            for doc in docs:
                raw_src = doc.get("source_path")
                if not raw_src:
                    continue
                try:
                    if Path(str(raw_src)).resolve().is_relative_to(resolved_dir):
                        return True
                except Exception:
                    return True
            return False
        except Exception:
            return True

    async def _safe_remove_upload_dir(c: AppContainer, dest_path: Path) -> None:
        try:
            target_dir = dest_path.resolve().parent
            upload_root = c.upload_dir.resolve()
            if target_dir == upload_root or not target_dir.is_relative_to(upload_root):
                return
        except Exception:
            return
        referenced = await asyncio.to_thread(_is_upload_dir_referenced, c, target_dir)
        if not referenced:
            await asyncio.to_thread(shutil.rmtree, target_dir, ignore_errors=True)

    async def _run_ingest_pipeline(
        c: AppContainer,
        dest_path: Path,
        domain: str,
        force: bool,
        skip_structured: bool,
    ) -> UploadResponse:
        async with c.ingest_lock:
            pipeline = c.build_pipeline(domain=domain)
            try:
                res = await pipeline.ingest_pdf(
                    dest_path, force=force, skip_structured=skip_structured
                )
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(asyncio.to_thread(c.retriever.refresh_bm25))
                except Exception:
                    pass
                try:
                    await asyncio.shield(_safe_remove_upload_dir(c, dest_path))
                except Exception:
                    pass
                raise
            except Exception:
                # 若更新已有文档时中途失败，立即同步内存 BM25；仅在无任何文档记录引用该目录时才清理
                try:
                    await asyncio.to_thread(c.retriever.refresh_bm25)
                except Exception:
                    pass
                await _safe_remove_upload_dir(c, dest_path)
                raise

            if res.status in ("indexed", "updated"):
                # 增量更新该文档的 BM25 分块并在线程池执行，不阻塞事件循环
                await asyncio.to_thread(c.retriever.upsert_bm25_for_doc, res.doc_id)
            elif res.status == "skipped":
                # 幂等去重跳过时核对无引用后再回收本次临时上传目录，防止 data/uploads/req_* 无限膨胀
                await _safe_remove_upload_dir(c, dest_path)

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

    @app.post("/api/documents/upload", response_model=UploadResponse)
    async def upload_document(
        file: UploadFile = File(...),
        domain: str = Form(default="general"),
        force: bool = Form(default=False),
        skip_structured: bool = Form(default=False),
    ) -> UploadResponse:
        c = _ctx()
        if domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{domain}'，可用插件: {list(c.plugins.keys())}",
            )
        raw_name = file.filename or "document.pdf"
        if not raw_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="仅支持上传 PDF 文件")

        safe_name = _safe_filename(raw_name)
        # 按请求隔离独立子目录，既彻底避免同名文件并发覆盖，又保留原始 file_name 供展示与元数据识别
        req_dir = c.upload_dir / f"req_{uuid.uuid4().hex[:8]}"
        dest_path = req_dir / safe_name
        max_bytes = max(1, int(c.settings.max_upload_mb)) * 1024 * 1024
        await _save_upload_with_limit(file, dest_path, max_bytes)
        return await _run_ingest_pipeline(c, dest_path, domain, force, skip_structured)

    @app.post("/api/documents/upload_async", status_code=202, response_model=AsyncUploadResponse)
    async def upload_document_async(
        file: UploadFile = File(...),
        domain: str = Form(default="general"),
        force: bool = Form(default=False),
        skip_structured: bool = Form(default=False),
    ) -> AsyncUploadResponse:
        """非阻塞后台上传接口：立即返回 job_id，通过 /api/jobs/{job_id} 轮询入库进度。"""
        c = _ctx()
        if domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{domain}'，可用插件: {list(c.plugins.keys())}",
            )
        raw_name = file.filename or "document.pdf"
        if not raw_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="仅支持上传 PDF 文件")

        safe_name = _safe_filename(raw_name)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        dest_path = c.upload_dir / job_id / safe_name
        max_bytes = max(1, int(c.settings.max_upload_mb)) * 1024 * 1024
        await _save_upload_with_limit(file, dest_path, max_bytes)

        await _offload(c, c.sqlite_store.create_ingest_job, job_id, safe_name, domain)

        mark_ingest_job_active(job_id)

        async def _bg_worker() -> None:
            try:
                await _offload(c, c.sqlite_store.update_ingest_job, job_id, status="running")
                resp = await _run_ingest_pipeline(
                    c, dest_path, domain, force, skip_structured
                )
                await _offload(
                    c,
                    c.sqlite_store.update_ingest_job,
                    job_id,
                    status="done",
                    result=resp.model_dump(),
                )
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(
                        _offload(
                            c,
                            c.sqlite_store.update_ingest_job,
                            job_id,
                            status="failed",
                            error_message="服务关停导致后台入库被取消",
                        )
                    )
                except Exception:
                    pass
                raise
            except Exception as exc:
                await _offload(
                    c,
                    c.sqlite_store.update_ingest_job,
                    job_id,
                    status="failed",
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            finally:
                unmark_ingest_job_active(job_id)

        task = asyncio.create_task(_bg_worker())
        bg_tasks.add(task)
        c.bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        task.add_done_callback(c.bg_tasks.discard)
        return AsyncUploadResponse(
            job_id=job_id,
            file_name=safe_name,
            domain=domain,
            status="queued",
        )

    @app.get("/api/jobs/{job_id}")
    async def get_ingest_job(job_id: str) -> Dict[str, Any]:
        c = _ctx()
        job = await _offload(c, c.sqlite_store.get_ingest_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="入库任务不存在")
        return job

    # ---------- 4. 动态挂载各领域插件专属路由（底座零领域硬编码） ----------
    route_plugins = (
        container.plugins if container is not None else create_default_plugins()
    )
    for plugin in route_plugins.values():
        plugin.register_routes(app, _ctx)

    # ---------- 4.5 原生 MCP Streamable HTTP 路由（零领域耦合） ----------
    app.include_router(create_mcp_router(_ctx))

    # ---------- 4.6 显式 StateGraph 深度研究工作流路由（Human-in-the-Loop） ----------
    @app.post("/api/research/start")
    async def start_research(req: ResearchStartRequest) -> Dict[str, Any]:
        c = _ctx()
        if req.domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{req.domain}'，可用插件: {list(c.plugins.keys())}",
            )
        decision = inspect_user_input(req.question)
        if not decision.allowed:
            raise HTTPException(
                status_code=400,
                detail=f"请求已由安全护栏拦截：{decision.reason}",
            )
        if req.session_id and req.session_id.strip():
            sid = req.session_id.strip()
            try:
                await _offload(
                    c,
                    c.sqlite_store.ensure_session,
                    sid,
                    title=req.question[:60],
                    domain=req.domain,
                )
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        workflow = await asyncio.to_thread(
            c.build_research_workflow, domain=req.domain, mode=req.mode
        )
        async with c.chat_semaphore:
            try:
                return await workflow.start(
                    question=req.question,
                    domain=req.domain,
                    session_id=req.session_id,
                    require_approval=req.require_approval,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/research/{run_id}/resume")
    async def resume_research(
        run_id: str, req: ResearchResumeRequest
    ) -> Dict[str, Any]:
        c = _ctx()
        if req.feedback:
            decision = inspect_user_input(req.feedback)
            if not decision.allowed:
                raise HTTPException(
                    status_code=400,
                    detail=f"审批意见触发安全护栏拦截：{decision.reason}",
                )
        record = await _offload(c, c.research_checkpointer.load, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"研究运行不存在: {run_id}")
        domain = str(record.get("domain") or "general")
        if domain not in c.plugins:
            domain = next(iter(c.plugins.keys()), "general")
        workflow = await asyncio.to_thread(c.build_research_workflow, domain=domain)
        async with c.chat_semaphore:
            try:
                return await workflow.resume(
                    run_id=run_id,
                    approved=req.approved,
                    feedback=req.feedback,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/research/{run_id}")
    async def get_research_state(run_id: str) -> Dict[str, Any]:
        c = _ctx()
        record = await _offload(c, c.research_checkpointer.load, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"研究运行不存在: {run_id}")
        return DeepResearchWorkflow.format_public_result(record)

    # ---------- 4.7 跨会话长期记忆管理（按 domain 强隔离） ----------
    @app.get("/api/memories")
    async def list_memories(
        domain: str = Query(default="general"),
        q: str = Query(default=""),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Dict[str, Any]:
        c = _ctx()
        if domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{domain}'，可用插件: {list(c.plugins.keys())}",
            )
        if q.strip():
            items = await _offload(
                c, c.sqlite_store.search_memories, domain, q.strip(), limit=limit
            )
        else:
            items = await _offload(
                c, c.sqlite_store.list_memories, domain, limit=limit
            )
        return {"domain": domain, "total": len(items), "memories": items}

    @app.post("/api/memories")
    async def create_memory(req: MemoryCreateRequest) -> Dict[str, Any]:
        c = _ctx()
        if req.domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{req.domain}'，可用插件: {list(c.plugins.keys())}",
            )
        decision = inspect_user_input(req.content)
        if not decision.allowed:
            raise HTTPException(
                status_code=400,
                detail=f"记忆内容触发安全护栏拦截：{decision.reason}",
            )
        content = req.content.strip()
        if not content:
            raise HTTPException(status_code=400, detail="记忆内容不能为空")
        return await _offload(
            c,
            c.sqlite_store.save_memory,
            req.domain,
            content,
            category=req.category.strip() or "fact",
            source_session_id=req.source_session_id,
        )

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(
        memory_id: str,
        domain: str = Query(..., min_length=1, description="必填：记忆所属领域工作区"),
    ) -> Dict[str, Any]:
        c = _ctx()
        target_domain = (domain or "").strip().lower()
        if not target_domain:
            raise HTTPException(status_code=400, detail="domain 参数不能为空")
        if target_domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{domain}'，可用插件: {list(c.plugins.keys())}",
            )
        deleted = await _offload(
            c, c.sqlite_store.delete_memory, memory_id, domain=target_domain
        )
        if not deleted:
            raise HTTPException(status_code=404, detail=f"记忆不存在: {memory_id}")
        return {"ok": True, "memory_id": memory_id, "domain": target_domain}

    # ---------- 5. Trace 可观测性监控 ----------
    @app.get("/api/traces")
    async def list_traces(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
        c = _ctx()
        traces = await _offload(c, c.sqlite_store.list_traces, limit=limit)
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
