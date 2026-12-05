# -*- coding: utf-8 -*-
"""通用混合检索引擎：Dense(Qdrant) + Sparse(BM25) + RRF 融合 + 批量回查父块去重 + 可观测 Reranker。"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from src.core.embeddings import BaseEmbedder
from src.core.storage import SQLiteStore

from .bm25_index import BM25Index
from .reranker import BaseReranker
from .vector_store import QdrantVectorStore

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    page_num: int
    chunk_type: str
    text: str
    score: float
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    rerank_degraded: bool = False
    parent_id: Optional[str] = None
    expanded_from_parent: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """领域无关的混合检索调度器，支持四种检索模式、批量 SQLite 回查与显式降级观测。"""

    def __init__(
        self,
        *,
        sqlite_store: SQLiteStore,
        vector_store: QdrantVectorStore,
        embedder: BaseEmbedder,
        bm25_index: BM25Index,
        reranker: Optional[BaseReranker] = None,
        rrf_k: int = 60,
        embed_cache_size: int = 128,
    ) -> None:
        self.sqlite_store = sqlite_store
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.rrf_k = max(1, rrf_k)
        self._embed_cache_size = max(1, embed_cache_size)
        self._embed_cache: OrderedDict[str, List[float]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._bm25_ready = False
        self._thread_local = threading.local()

    @property
    def last_search_meta(self) -> Dict[str, Any]:
        """每线程独立的最近一次检索元信息，避免高并发场景下跨线程覆盖。"""
        return getattr(self._thread_local, "last_search_meta", {})

    @last_search_meta.setter
    def last_search_meta(self, value: Dict[str, Any]) -> None:
        self._thread_local.last_search_meta = value

    def refresh_bm25(self) -> int:
        """从 SQLite 全量加载可检索分块，初始化 BM25 索引。"""
        count = self.bm25_index.build(self.sqlite_store.get_searchable_chunks())
        self._bm25_ready = True
        return count

    def upsert_bm25_for_doc(self, doc_id: str) -> int:
        """增量更新单个文档的 BM25 分块，避免上传单份 PDF 时全量重新分词。"""
        if not self._bm25_ready:
            return self.refresh_bm25()
        doc_chunks = self.sqlite_store.get_searchable_chunks_by_doc(doc_id)
        return self.bm25_index.upsert_doc_chunks(doc_id, doc_chunks)

    def clear_embed_cache(self) -> None:
        """清空 Query Embedding LRU 缓存（供公平冷启动延迟评测使用）。"""
        with self._cache_lock:
            self._embed_cache.clear()

    def _ensure_bm25(self) -> None:
        if not self._bm25_ready:
            self.refresh_bm25()

    def _embed_query_cached(self, query: str) -> tuple[List[float], bool]:
        key = query.strip()
        with self._cache_lock:
            if key in self._embed_cache:
                self._embed_cache.move_to_end(key)
                return self._embed_cache[key], True
        vec = self.embedder.embed_query(key)
        with self._cache_lock:
            self._embed_cache[key] = vec
            if len(self._embed_cache) > self._embed_cache_size:
                self._embed_cache.popitem(last=False)
        return vec, False

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        mode: RetrievalMode = "hybrid",
        expand_parent: bool = True,
        recall_k: int = 20,
        use_embed_cache: bool = True,
    ) -> List[RetrievedChunk]:
        if not (query or "").strip():
            self.last_search_meta = {"embed_cache_hit": False, "rerank_degraded": False}
            return []

        fetch_k = max(recall_k, top_k * 3)
        dense_ranks: Dict[str, int] = {}
        dense_scores: Dict[str, float] = {}
        bm25_ranks: Dict[str, int] = {}
        bm25_scores: Dict[str, float] = {}
        chunk_cache: Dict[str, Dict[str, Any]] = {}
        embed_cache_hit = False

        if mode in ("dense", "hybrid", "hybrid_rerank"):
            if use_embed_cache:
                q_vec, embed_cache_hit = self._embed_query_cached(query)
            else:
                q_vec = self.embedder.embed_query(query.strip())
            v_hits = self.vector_store.search(q_vec, top_k=fetch_k, filters=filters)
            for rank, h in enumerate(v_hits, 1):
                dense_ranks[h.chunk_id] = rank
                dense_scores[h.chunk_id] = h.score

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            self._ensure_bm25()
            b_hits = self.bm25_index.search(query, top_k=fetch_k, filters=filters)
            for rank, h in enumerate(b_hits, 1):
                bm25_ranks[h.chunk_id] = rank
                bm25_scores[h.chunk_id] = h.score
                chunk_cache[h.chunk_id] = h.chunk

        all_ids = list(dict.fromkeys(list(dense_ranks.keys()) + list(bm25_ranks.keys())))
        if not all_ids:
            self.last_search_meta = {
                "embed_cache_hit": embed_cache_hit,
                "rerank_degraded": False,
            }
            return []

        scored: List[tuple[str, float, Optional[float]]] = []
        for cid in all_ids:
            if mode == "dense":
                sc = dense_scores[cid]
                rrf = None
            elif mode == "bm25":
                sc = bm25_scores[cid]
                rrf = None
            else:
                rrf_val = 0.0
                if cid in dense_ranks:
                    rrf_val += 1.0 / (self.rrf_k + dense_ranks[cid])
                if cid in bm25_ranks:
                    rrf_val += 1.0 / (self.rrf_k + bm25_ranks[cid])
                sc = rrf_val
                rrf = rrf_val
            scored.append((cid, sc, rrf))

        scored.sort(key=lambda x: -x[1])

        # 批量回查缺失的候选块和父块，彻底消除 N+1 查库
        candidate_limit = top_k * 4 if mode == "hybrid_rerank" else top_k
        prefetch_ids = [
            cid for cid, _, _ in scored[: max(candidate_limit * 3, 24)] if cid not in chunk_cache
        ]
        if prefetch_ids:
            chunk_cache.update(self.sqlite_store.get_chunks_by_ids(prefetch_ids))

        parent_ids_to_fetch: List[str] = []
        if expand_parent:
            for cid, _, _ in scored[: max(candidate_limit * 3, 24)]:
                rc = chunk_cache.get(cid)
                if rc and rc.get("chunk_type") == "child" and rc.get("parent_id"):
                    pid = str(rc["parent_id"])
                    if pid not in chunk_cache:
                        parent_ids_to_fetch.append(pid)
        if parent_ids_to_fetch:
            chunk_cache.update(self.sqlite_store.get_chunks_by_ids(parent_ids_to_fetch))

        candidates: List[RetrievedChunk] = []
        seen_parent_ids: set[str] = set()

        for cid, sc, rrf in scored:
            raw_chunk = chunk_cache.get(cid) or self.sqlite_store.get_chunk_by_id(cid)
            if raw_chunk is None:
                continue

            parent_id = raw_chunk.get("parent_id")
            text = raw_chunk["text"]
            expanded = False

            if expand_parent and raw_chunk.get("chunk_type") == "child" and parent_id:
                if parent_id in seen_parent_ids:
                    continue
                parent_row = chunk_cache.get(parent_id) or self.sqlite_store.get_chunk_by_id(
                    parent_id
                )
                if parent_row is not None:
                    text = parent_row["text"]
                    expanded = True
                seen_parent_ids.add(parent_id)

            candidates.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=raw_chunk["doc_id"],
                    page_num=int(raw_chunk["page_num"]),
                    chunk_type=str(raw_chunk["chunk_type"]),
                    text=text,
                    score=float(sc),
                    dense_score=dense_scores.get(cid),
                    bm25_score=bm25_scores.get(cid),
                    rrf_score=rrf,
                    parent_id=parent_id,
                    expanded_from_parent=expanded,
                    metadata=dict(raw_chunk.get("metadata", {})),
                )
            )
            if len(candidates) >= candidate_limit:
                break

        rerank_degraded = False
        rerank_error: Optional[str] = None
        if mode == "hybrid_rerank" and self.reranker is not None and candidates:
            rerank_items = self.reranker.rerank(
                query, [c.text for c in candidates], top_n=top_k
            )
            rerank_degraded = any(bool(it.degraded) for it in rerank_items)
            rerank_error = next((it.error for it in rerank_items if it.error), None)
            reranked: List[RetrievedChunk] = []
            for it in rerank_items:
                item = candidates[it.index]
                item.rerank_score = it.score
                item.rerank_degraded = bool(it.degraded)
                if it.score > 0 and not item.rerank_degraded:
                    item.score = it.score
                reranked.append(item)
            self.last_search_meta = {
                "embed_cache_hit": embed_cache_hit,
                "rerank_degraded": rerank_degraded,
                "rerank_error": rerank_error,
            }
            return reranked[:top_k]

        self.last_search_meta = {
            "embed_cache_hit": embed_cache_hit,
            "rerank_degraded": False,
            "rerank_error": None,
        }
        return candidates[:top_k]
