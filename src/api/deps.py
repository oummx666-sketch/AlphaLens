# -*- coding: utf-8 -*-
"""FastAPI 全局运行时依赖容器（通过插件注册表动态装配，零硬编码具体领域插件）。"""
from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.core.agent import (
    AgentEngine,
    ConversationMemory,
    DeepResearchWorkflow,
    SQLiteCheckpointer,
    ToolRegistry,
    build_core_tools,
    build_memory_tools,
)
from src.core.config import PROJECT_ROOT, Settings, get_settings
from src.core.domain import DomainPlugin
from src.core.embeddings import BaseEmbedder, create_embedder
from src.core.ingestion import IngestionPipeline
from src.core.ingestion.pipeline import is_doc_actively_ingesting
from src.core.llm import LLMClient
from src.core.retrieval import (
    APIReranker,
    BM25Index,
    HybridRetriever,
    QdrantVectorStore,
)
from src.core.storage import SQLiteStore
from src.domains.registry import create_default_plugins


_ACTIVE_JOBS_LOCK = threading.Lock()
_ACTIVE_INGEST_JOBS: Set[str] = set()


def mark_ingest_job_active(job_id: str) -> None:
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_INGEST_JOBS.add(job_id)


def unmark_ingest_job_active(job_id: str) -> None:
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_INGEST_JOBS.discard(job_id)


class AppContainer:
    """进程级单例资源容器，支持测试环境注入自定义 Mock/内存实例与外部领域插件。"""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        sqlite_store: Optional[SQLiteStore] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        embedder: Optional[BaseEmbedder] = None,
        llm_client: Optional[LLMClient] = None,
        upload_dir: Optional[Path] = None,
        plugins: Optional[Dict[str, DomainPlugin]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()

        self.sqlite_store = sqlite_store or SQLiteStore(self.settings.sqlite_path)
        self.plugins: Dict[str, DomainPlugin] = (
            dict(plugins) if plugins is not None else create_default_plugins()
        )
        for plugin in self.plugins.values():
            plugin.ensure_schema(self.sqlite_store)

        self.vector_store = vector_store or QdrantVectorStore(
            path=self.settings.qdrant_path,
            collection_name=self.settings.qdrant_collection,
            vector_dim=self.settings.embedding_dim,
        )
        self.embedder = embedder or create_embedder(self.settings)
        # 并发门控：LLM 在途调用、线程池 I/O 下沉、整轮问答各一道独立信号量
        self.max_io_concurrency = max(4, int(getattr(self.settings, "max_io_concurrency", 32)))
        self.max_llm_concurrency = max(1, int(getattr(self.settings, "llm_max_concurrency", 8)))
        self.max_chat_concurrency = max(
            1, int(getattr(self.settings, "max_chat_concurrency", 16))
        )
        self.io_semaphore = asyncio.Semaphore(self.max_io_concurrency)
        self.llm_semaphore = asyncio.Semaphore(self.max_llm_concurrency)
        self.chat_semaphore = asyncio.Semaphore(self.max_chat_concurrency)
        self.llm_client = llm_client or LLMClient(
            api_key=self.settings.deepseek_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
            max_concurrency=self.max_llm_concurrency,
        )
        self.upload_dir = upload_dir or (PROJECT_ROOT / "data" / "uploads")
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        dict_paths = []
        for p in self.plugins.values():
            dict_paths.extend(p.get_user_dict_paths())

        self.bm25_index = BM25Index(user_dict_paths=dict_paths)
        self.reranker = (
            APIReranker(
                api_key=self.settings.siliconflow_api_key,
                api_url=self.settings.rerank_api_url,
                model=self.settings.rerank_model,
            )
            if self.settings.siliconflow_api_key
            else None
        )
        self.retriever = HybridRetriever(
            sqlite_store=self.sqlite_store,
            vector_store=self.vector_store,
            embedder=self.embedder,
            bm25_index=self.bm25_index,
            reranker=self.reranker,
            rrf_k=self.settings.rrf_k,
        )
        self.retriever.refresh_bm25()

        self.memory = ConversationMemory(
            sqlite_store=self.sqlite_store,
            window_turns=self.settings.memory_window_turns,
        )
        self.research_checkpointer = SQLiteCheckpointer(self.sqlite_store.db_path)
        # 上传入库写锁、按 session 粒度的问答串行锁与进程级后台任务集合
        self.ingest_lock = asyncio.Lock()
        self._session_locks: Dict[str, asyncio.Lock] = {}
        self.bg_tasks: Set[asyncio.Task[Any]] = set()
        # 启动时核对上次异常关停遗留的孤立入库任务，避免前端永久轮询超时
        self._recover_orphaned_ingest_jobs()

    def _recover_orphaned_ingest_jobs(self) -> None:
        """启动恢复：仅清理非活跃的孤立入库任务与半成品 indexing 文档（含残余分块与向量点）。"""
        orphaned_doc_ids: List[str] = []
        try:
            with _ACTIVE_JOBS_LOCK:
                active_jobs = set(_ACTIVE_INGEST_JOBS)
            with self.sqlite_store.lock:
                rows = self.sqlite_store.conn.execute(
                    "SELECT job_id FROM ingest_jobs WHERE status IN ('queued', 'running')"
                ).fetchall()
                stale_jobs = [
                    str(r["job_id"]) for r in rows if str(r["job_id"]) not in active_jobs
                ]
                for jid in stale_jobs:
                    self.sqlite_store.conn.execute(
                        """
                        UPDATE ingest_jobs
                        SET status = 'failed',
                            error_message = '服务重启导致后台入库中断，请重新上传'
                        WHERE job_id = ? AND status IN ('queued', 'running')
                        """,
                        (jid,),
                    )
                doc_rows = self.sqlite_store.conn.execute(
                    "SELECT doc_id FROM documents WHERE status = 'indexing'"
                ).fetchall()
                for dr in doc_rows:
                    did = str(dr["doc_id"])
                    if is_doc_actively_ingesting(did):
                        continue
                    orphaned_doc_ids.append(did)
                    self.sqlite_store.conn.execute(
                        "DELETE FROM chunks WHERE doc_id = ?", (did,)
                    )
                    self.sqlite_store.conn.execute(
                        """
                        UPDATE documents
                        SET status = 'failed', chunk_count = 0
                        WHERE doc_id = ? AND status = 'indexing'
                        """,
                        (did,),
                    )
                self.sqlite_store.conn.commit()
        except Exception:
            pass

        for did in orphaned_doc_ids:
            try:
                self.vector_store.delete_by_doc_id(did)
            except Exception:
                pass
            try:
                self.retriever.bm25_index.remove_doc(did)
            except Exception:
                pass

    def get_session_lock(self, session_id: str) -> asyncio.Lock:
        key = (session_id or "").strip()
        lock = self._session_locks.get(key)
        if lock is None:
            if len(self._session_locks) > 512:
                # 清理空闲锁防止长期运行字典无限增长
                idle = [k for k, v in self._session_locks.items() if not v.locked()]
                for k in idle[:256]:
                    self._session_locks.pop(k, None)
            lock = asyncio.Lock()
            self._session_locks[key] = lock
        return lock

    def get_plugin(self, domain: str) -> DomainPlugin:
        key = (domain or "").strip().lower()
        if key not in self.plugins:
            raise ValueError(
                f"不支持的领域插件: {domain}，可用插件: {list(self.plugins.keys())}"
            )
        return self.plugins[key]

    def llm_circuit_breaker_snapshot(self) -> Dict[str, Any]:
        """暴露 LLM 熔断器状态快照；客户端未装配熔断器时返回结构一致的占位快照。"""
        getter = getattr(self.llm_client, "circuit_breaker_snapshot", None)
        if callable(getter):
            try:
                return dict(getter())
            except Exception:  # noqa: BLE001 - 观测接口绝不影响主流程
                pass
        from src.core.llm import disabled_snapshot

        return disabled_snapshot("llm")

    def build_agent(
        self,
        domain: str = "general",
        mode: Optional[str] = None,
        *,
        include_memory_tools: bool = True,
        strict_domain_isolation: bool = False,
    ) -> AgentEngine:
        plugin = self.get_plugin(domain)
        effective_mode = (
            mode
            if mode is not None
            else ("hybrid_rerank" if self.settings.use_rerank_default else "hybrid")
        )
        registry = ToolRegistry()
        registry.register_many(
            build_core_tools(
                sqlite_store=self.sqlite_store,
                hybrid_retriever=self.retriever,
                default_mode=effective_mode,  # type: ignore[arg-type]
                plugin=plugin,
                strict_domain_isolation=strict_domain_isolation,
            )
        )
        if include_memory_tools:
            registry.register_many(
                build_memory_tools(self.sqlite_store, domain=plugin.name)
            )
        registry.register_many(plugin.get_tools(self.sqlite_store, self.retriever))
        return AgentEngine(
            llm_client=self.llm_client,
            tool_registry=registry,
            memory=self.memory,
            sqlite_store=self.sqlite_store,
            system_prompt_addon=plugin.get_system_prompt_addon(),
            max_steps=self.settings.agent_max_steps,
            enable_query_rewrite=self.settings.enable_query_rewrite,
            bg_tasks=self.bg_tasks,
        )

    def build_research_workflow(
        self, domain: str = "general", mode: Optional[str] = None
    ) -> DeepResearchWorkflow:
        """按领域插件动态装配显式 StateGraph 深度研究工作流（复用同一份工具注册与断点库）。"""
        plugin = self.get_plugin(domain)
        effective_mode = (
            mode
            if mode is not None
            else ("hybrid_rerank" if self.settings.use_rerank_default else "hybrid")
        )
        registry = ToolRegistry()
        registry.register_many(
            build_core_tools(
                sqlite_store=self.sqlite_store,
                hybrid_retriever=self.retriever,
                default_mode=effective_mode,  # type: ignore[arg-type]
                plugin=plugin,
            )
        )
        registry.register_many(plugin.get_tools(self.sqlite_store, self.retriever))
        return DeepResearchWorkflow(
            llm_client=self.llm_client,
            tool_registry=registry,
            checkpointer=self.research_checkpointer,
            sqlite_store=self.sqlite_store,
        )

    def build_pipeline(self, domain: str = "general") -> IngestionPipeline:
        plugin = self.get_plugin(domain)
        return IngestionPipeline(
            sqlite_store=self.sqlite_store,
            vector_store=self.vector_store,
            embedder=self.embedder,
            plugin=plugin,
            llm_client=self.llm_client if self.settings.deepseek_api_key else None,
        )

    async def delete_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """完整生命周期清理：领域业务表 -> Qdrant 向量点 -> SQLite 文档/分块 -> 内存 BM25 -> 上传临时目录。"""
        async with self.ingest_lock:
            doc = await asyncio.to_thread(self.sqlite_store.get_document_by_id, doc_id)
            if not doc:
                return None
            dom = str(doc.get("domain") or "general")
            plugin = self.plugins.get(dom)
            if plugin is not None:
                await asyncio.to_thread(
                    plugin.on_document_deleted, doc_id, self.sqlite_store
                )
            await asyncio.to_thread(self.vector_store.delete_by_doc_id, doc_id)
            await asyncio.to_thread(self.sqlite_store.delete_document, doc_id)
            await asyncio.to_thread(self.retriever.bm25_index.remove_doc, doc_id)
            # 若为 Web 上传目录（data/uploads/req_* 或 job_*）内的文件，顺带回收临时目录防磁盘膨胀
            raw_src = doc.get("source_path")
            if raw_src:
                try:
                    src_parent = Path(str(raw_src)).resolve().parent
                    upload_root = self.upload_dir.resolve()
                    if src_parent != upload_root and src_parent.is_relative_to(upload_root):
                        await asyncio.to_thread(
                            shutil.rmtree, src_parent, ignore_errors=True
                        )
                except Exception:
                    pass
            return doc

    async def close(self) -> None:
        pending = list(self.bg_tasks)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            self.bg_tasks.clear()
        if hasattr(self.llm_client, "close"):
            await self.llm_client.close()
        self.research_checkpointer.close()
        self.vector_store.close()
        self.sqlite_store.close()
