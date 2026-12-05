# -*- coding: utf-8 -*-
from pathlib import Path
from typing import List, Sequence

import httpx

from src.core.embeddings.base import BaseEmbedder
from src.core.retrieval import (
    APIReranker,
    BM25Index,
    HybridRetriever,
    QdrantVectorStore,
)
from src.core.storage import SQLiteStore


class _CountingEmbedder(BaseEmbedder):
    def __init__(self) -> None:
        self.query_calls = 0

    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "counting-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        self.query_calls += 1
        out: List[List[float]] = []
        for t in texts:
            if "白酒" in t or "茅台" in t:
                out.append([1.0, 0.0, 0.0, 0.0])
            elif "新能源" in t or "电池" in t:
                out.append([0.0, 1.0, 0.0, 0.0])
            else:
                out.append([0.2, 0.2, 0.9, 0.0])
        return out


def _seed_store(tmp_path: Path):
    store = SQLiteStore(tmp_path / "ret.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    embedder = _CountingEmbedder()

    store.upsert_document(
        doc_id="doc_1",
        source_path="/fake/doc1.pdf",
        file_name="doc1.pdf",
        sha256="hash1",
        domain="finance",
        total_pages=2,
        chunk_count=4,
        metadata={"stock_code": "600519", "period": "2025A", "doc_label": "贵州茅台 2025A"},
    )
    chunks = [
        {
            "chunk_id": "doc_1:p1:par0",
            "doc_id": "doc_1",
            "parent_id": None,
            "chunk_type": "parent",
            "page_num": 1,
            "chunk_index": 0,
            "text": "【完整父块】贵州茅台主营白酒业务，高端酱香酒产能稳步扩张，面临宏观消费波动风险。",
            "metadata": {"stock_code": "600519", "period": "2025A", "doc_label": "贵州茅台 2025A"},
            "is_searchable": False,
        },
        {
            "chunk_id": "doc_1:p1:par0:c0",
            "doc_id": "doc_1",
            "parent_id": "doc_1:p1:par0",
            "chunk_type": "child",
            "page_num": 1,
            "chunk_index": 1,
            "text": "贵州茅台主营白酒业务，高端酱香酒产能稳步扩张。",
            "metadata": {"stock_code": "600519", "period": "2025A", "doc_label": "贵州茅台 2025A"},
            "is_searchable": True,
        },
        {
            "chunk_id": "doc_1:p1:par0:c1",
            "doc_id": "doc_1",
            "parent_id": "doc_1:p1:par0",
            "chunk_type": "child",
            "page_num": 1,
            "chunk_index": 2,
            "text": "贵州茅台面临宏观消费波动风险与渠道库存管理挑战。",
            "metadata": {"stock_code": "600519", "period": "2025A", "doc_label": "贵州茅台 2025A"},
            "is_searchable": True,
        },
        {
            "chunk_id": "doc_1:p2:t0:0",
            "doc_id": "doc_1",
            "parent_id": None,
            "chunk_type": "table",
            "page_num": 2,
            "chunk_index": 3,
            "text": "| 项目 | 新能源电池收入 |\n| --- | --- |\n| 动力电池 | 3000亿 |",
            "metadata": {"stock_code": "300750", "period": "2025A", "doc_label": "宁德时代 2025A"},
            "is_searchable": True,
        },
    ]
    store.insert_chunks(chunks)
    searchable = [c for c in chunks if c["is_searchable"]]
    vecs = embedder.embed_texts([c["text"] for c in searchable])
    embedder.query_calls = 0
    vstore.upsert_points(
        [c["chunk_id"] for c in searchable],
        vecs,
        [c["metadata"] for c in searchable],
    )
    return store, vstore, embedder


def test_hybrid_rrf_parent_expansion_dedup_and_cache(tmp_path: Path):
    store, vstore, embedder = _seed_store(tmp_path)
    try:
        retriever = HybridRetriever(
            sqlite_store=store,
            vector_store=vstore,
            embedder=embedder,
            bm25_index=BM25Index(),
        )
        retriever.refresh_bm25()

        # 两个子块共享同一个 parent_id，expand_parent=True 时应合并去重为 1 条完整父块
        hits = retriever.search(
            "茅台白酒风险",
            top_k=5,
            filters={"stock_code": "600519"},
            mode="hybrid",
            expand_parent=True,
        )
        assert len(hits) == 1
        assert hits[0].expanded_from_parent is True
        assert "【完整父块】" in hits[0].text
        assert hits[0].rrf_score is not None and hits[0].rrf_score > 0
        assert embedder.query_calls == 1

        # 相同 query 再次查询应命中 LRU 缓存（query_calls 不增加）
        hits2 = retriever.search(
            "茅台白酒风险",
            top_k=5,
            filters={"stock_code": "600519"},
            mode="hybrid",
            expand_parent=True,
        )
        assert len(hits2) == 1
        assert embedder.query_calls == 1
    finally:
        vstore.close()
        store.close()


def test_api_reranker_success_and_fallback(tmp_path: Path):
    store, vstore, embedder = _seed_store(tmp_path)
    try:
        # 1. 成功重排：把第 2 条反转到第 1 位
        def _ok_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"results": [{"index": 1, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.30}]},
            )

        ok_client = httpx.Client(transport=httpx.MockTransport(_ok_handler))
        reranker = APIReranker(api_key="k", http_client=ok_client)
        retriever = HybridRetriever(
            sqlite_store=store,
            vector_store=vstore,
            embedder=embedder,
            bm25_index=BM25Index(),
            reranker=reranker,
        )
        hits = retriever.search("茅台", top_k=2, mode="hybrid_rerank", expand_parent=False)
        assert len(hits) == 2
        assert hits[0].rerank_score == 0.95
        ok_client.close()

        # 2. 服务端 503 异常自动降级不崩溃
        def _err_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="Service Unavailable")

        err_client = httpx.Client(transport=httpx.MockTransport(_err_handler))
        retriever.reranker = APIReranker(api_key="k", http_client=err_client)
        hits_fallback = retriever.search("茅台", top_k=2, mode="hybrid_rerank", expand_parent=False)
        assert len(hits_fallback) == 2
        assert hits_fallback[0].rerank_score == 0.0
        err_client.close()
    finally:
        vstore.close()
        store.close()
