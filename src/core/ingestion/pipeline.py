# -*- coding: utf-8 -*-
"""通用增量文档入库流水线：SHA-256 幂等去重 + 非阻塞线程池执行 + Qdrant/SQLite 双写一致性 + 插件钩子。"""
from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.domain import DomainPlugin, GeneralPlugin
from src.core.embeddings import BaseEmbedder
from src.core.llm import LLMClient
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore

from .chunker import build_chunks_from_pages
from .pdf_parser import extract_pdf_pages


@dataclass
class IngestResult:
    doc_id: str
    file_name: str
    source_path: str
    sha256: str
    status: str  # 'indexed' | 'updated' | 'skipped'
    total_pages: int = 0
    total_chunks: int = 0
    searchable_chunks: int = 0
    elapsed_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    plugin_result: Dict[str, Any] = field(default_factory=dict)


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_doc_id(source_path: Path, domain: Optional[str] = None) -> str:
    resolved = str(source_path.resolve()).lower()
    key = f"{domain.strip().lower()}:{resolved}" if domain else resolved
    return "doc_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


class IngestionPipeline:
    """领域无关的文档增量入库调度器（全部 CPU/IO 重活自动卸载至线程池，保障事件循环不阻塞）。"""

    def __init__(
        self,
        *,
        sqlite_store: SQLiteStore,
        vector_store: QdrantVectorStore,
        embedder: BaseEmbedder,
        plugin: Optional[DomainPlugin] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.sqlite_store = sqlite_store
        self.vector_store = vector_store
        self.embedder = embedder
        self.plugin = plugin or GeneralPlugin()
        self.llm_client = llm_client

    async def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        force: bool = False,
        skip_structured: bool = False,
    ) -> IngestResult:
        t0 = time.perf_counter()
        path = Path(pdf_path).resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF 文件不存在: {path}")

        sha256 = await asyncio.to_thread(compute_file_sha256, path)
        source_str = str(path)
        domain_name = self.plugin.name
        doc_id = make_doc_id(path, domain=domain_name)

        # (domain, sha256) 与 (domain, source_path) 域级幂等：同 PDF 迁域重传不跨领域静默跳过
        existing_by_source = self.sqlite_store.get_document_by_source(
            source_str, domain=domain_name
        )
        existing_by_hash = self.sqlite_store.get_document_by_sha256(
            sha256, domain=domain_name
        )

        if not force:
            if (
                existing_by_source
                and existing_by_source["sha256"] == sha256
                and existing_by_source["status"] == "indexed"
            ):
                return IngestResult(
                    doc_id=existing_by_source["doc_id"],
                    file_name=path.name,
                    source_path=source_str,
                    sha256=sha256,
                    status="skipped",
                    total_pages=existing_by_source["total_pages"],
                    total_chunks=existing_by_source["chunk_count"],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    metadata=existing_by_source["metadata"],
                )
            if existing_by_hash and existing_by_hash["status"] == "indexed":
                return IngestResult(
                    doc_id=existing_by_hash["doc_id"],
                    file_name=path.name,
                    source_path=source_str,
                    sha256=sha256,
                    status="skipped",
                    total_pages=existing_by_hash["total_pages"],
                    total_chunks=existing_by_hash["chunk_count"],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    metadata=existing_by_hash["metadata"],
                )

        existing_target = existing_by_source or existing_by_hash
        is_update = existing_target is not None
        if existing_target is not None:
            doc_id = existing_target["doc_id"]

        # 1. 在后台线程调用子进程隔离 PDF 解析，绝不阻塞 FastAPI 事件循环
        table_rules = self.plugin.get_table_rules()
        pages = await asyncio.to_thread(
            extract_pdf_pages,
            path,
            path.stem,
            table_rules,
            45,
            True,
        )

        # 2. 单一真相源：插件在切块与写 Qdrant 前一次性定稿权威元数据与 doc_label
        raw_meta = self.plugin.extract_doc_metadata(path, pages)
        doc_meta = await self.plugin.enrich_doc_metadata(
            path,
            pages,
            raw_meta,
            llm_client=None if skip_structured else self.llm_client,
        )
        doc_meta["domain"] = self.plugin.name
        doc_label = self.plugin.format_doc_label(path, doc_meta)
        doc_meta["doc_label"] = doc_label
        for p in pages:
            for tbl in p.tables:
                tbl.doc_label = doc_label

        # 3. 切分 Parent-Child 正文块与完整表格块
        chunks = await asyncio.to_thread(
            build_chunks_from_pages,
            pages,
            doc_id=doc_id,
            base_metadata=doc_meta,
            header_prefix=f"[{doc_label}]" if doc_label else "",
        )
        searchable = [c for c in chunks if c.is_searchable]

        # 4. 在后台线程计算全部向量（先算完再动存储，异常时不破坏既有索引）
        vectors: List[List[float]] = []
        if searchable:
            vectors = await asyncio.to_thread(
                self.embedder.embed_texts, [c.text for c in searchable]
            )
            if len(vectors) != len(searchable):
                raise RuntimeError(
                    f"向量条数 ({len(vectors)}) 与可检索块条数 ({len(searchable)}) 不一致"
                )

        # 5. 若是更新/强制重入库，清理旧分块、旧向量及旧领域业务表记录
        if is_update or force:
            self.plugin.on_document_deleted(doc_id, self.sqlite_store)
            self.sqlite_store.delete_document_chunks(doc_id)
            await asyncio.to_thread(self.vector_store.delete_by_doc_id, doc_id)

        # 6. 双写状态机：先落 SQLite 为 indexing 状态 -> 写 chunks -> 写 Qdrant 并校验点数 -> 最后翻转为 indexed
        self.sqlite_store.upsert_document(
            doc_id=doc_id,
            source_path=source_str,
            file_name=path.name,
            sha256=sha256,
            domain=self.plugin.name,
            total_pages=len(pages),
            chunk_count=len(chunks),
            metadata=doc_meta,
            status="indexing",
        )
        try:
            self.sqlite_store.insert_chunks(
                [
                    {
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "parent_id": c.parent_id,
                        "chunk_type": c.chunk_type,
                        "page_num": c.page_num,
                        "chunk_index": c.chunk_index,
                        "text": c.text,
                        "metadata": c.metadata,
                        "is_searchable": c.is_searchable,
                    }
                    for c in chunks
                ]
            )

            if searchable:
                payloads = []
                for c in searchable:
                    pl = dict(c.metadata)
                    pl.update(
                        {
                            "doc_id": c.doc_id,
                            "parent_id": c.parent_id,
                            "chunk_type": c.chunk_type,
                            "page_num": c.page_num,
                            "file_name": path.name,
                        }
                    )
                    payloads.append(pl)
                written = await asyncio.to_thread(
                    self.vector_store.upsert_points,
                    [c.chunk_id for c in searchable],
                    vectors,
                    payloads,
                )
                if written != len(searchable):
                    raise RuntimeError(
                        f"Qdrant 写入点数 ({written}) 与预期可检索块数 ({len(searchable)}) 不一致"
                    )

            # 只有 SQLite 与 Qdrant 双方完全落盘且点数校验通过，才正式标记为 indexed
            self.sqlite_store.update_document_status(doc_id, "indexed")
        except Exception:
            try:
                self.sqlite_store.delete_document_chunks(doc_id)
            except Exception:
                pass
            try:
                await asyncio.to_thread(self.vector_store.delete_by_doc_id, doc_id)
            except Exception:
                pass
            self.sqlite_store.update_document_status(doc_id, "failed")
            raise

        # 7. 触发领域插件后处理钩子（例如抽取结构化指标落表）
        plugin_res = await self.plugin.on_document_ingested(
            doc_id=doc_id,
            pdf_path=path,
            pages=pages,
            metadata=doc_meta,
            sqlite_store=self.sqlite_store,
            llm_client=self.llm_client,
            skip_structured=skip_structured,
        )

        return IngestResult(
            doc_id=doc_id,
            file_name=path.name,
            source_path=source_str,
            sha256=sha256,
            status="updated" if is_update else "indexed",
            total_pages=len(pages),
            total_chunks=len(chunks),
            searchable_chunks=len(searchable),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata=doc_meta,
            plugin_result=plugin_res,
        )
