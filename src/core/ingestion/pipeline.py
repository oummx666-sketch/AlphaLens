# -*- coding: utf-8 -*-
"""通用增量文档入库流水线：SHA-256 幂等去重 + 删旧写新 + Qdrant/SQLite 写入 + 插件钩子。"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.embeddings import BaseEmbedder
from src.core.llm import LLMClient
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore
from src.domains.base import DomainPlugin, GeneralPlugin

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


def make_doc_id(source_path: Path) -> str:
    resolved = str(source_path.resolve()).lower()
    return "doc_" + hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:16]


class IngestionPipeline:
    """领域无关的文档增量入库调度器。"""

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

        sha256 = compute_file_sha256(path)
        source_str = str(path)
        doc_id = make_doc_id(path)

        existing_by_source = self.sqlite_store.get_document_by_source(source_str)
        existing_by_hash = self.sqlite_store.get_document_by_sha256(sha256)

        if not force:
            if existing_by_source and existing_by_source["sha256"] == sha256 and existing_by_source["status"] == "indexed":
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

        is_update = existing_by_source is not None
        if is_update:
            doc_id = existing_by_source["doc_id"]

        # 1. 通用 PDF 表格保真解析（子进程隔离防止 PyMuPDF 底层 C 段错误击穿主进程）
        table_rules = self.plugin.get_table_rules()
        pages = extract_pdf_pages(
            path, doc_label=path.stem, table_rules=table_rules, isolate_crash=True
        )

        # 2. 插件提取文档级元数据，并同步更新标签
        doc_meta = self.plugin.extract_doc_metadata(path, pages)
        doc_meta["domain"] = self.plugin.name
        doc_label = self.plugin.format_doc_label(path, doc_meta)
        for p in pages:
            for tbl in p.tables:
                tbl.doc_label = doc_label

        # 3. 切分 Parent-Child 正文块与完整表格块
        chunks = build_chunks_from_pages(
            pages,
            doc_id=doc_id,
            base_metadata=doc_meta,
            header_prefix=f"[{doc_label}]" if doc_label else "",
        )

        searchable = [c for c in chunks if c.is_searchable]

        # 4. 计算向量（先计算再删旧写新，保证异常时不破坏现有索引）
        vectors: List[List[float]] = []
        if searchable:
            vectors = self.embedder.embed_texts([c.text for c in searchable])
            if len(vectors) != len(searchable):
                raise RuntimeError(
                    f"向量条数 ({len(vectors)}) 与可检索块条数 ({len(searchable)}) 不一致"
                )

        # 5. 若是更新/强制重入库，清理旧数据
        if is_update or force:
            self.sqlite_store.delete_document_chunks(doc_id)
            self.vector_store.delete_by_doc_id(doc_id)

        # 6. 写入 SQLite documents & chunks
        self.sqlite_store.upsert_document(
            doc_id=doc_id,
            source_path=source_str,
            file_name=path.name,
            sha256=sha256,
            domain=self.plugin.name,
            total_pages=len(pages),
            chunk_count=len(chunks),
            metadata=doc_meta,
            status="indexed",
        )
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

        # 7. 写入 Qdrant 向量库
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
            self.vector_store.upsert_points(
                [c.chunk_id for c in searchable],
                vectors,
                payloads,
            )

        # 8. 触发领域插件后处理钩子（例如抽取多期财务指标落表）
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
