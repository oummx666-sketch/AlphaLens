# -*- coding: utf-8 -*-
from pathlib import Path
from typing import List, Sequence

import pymupdf
import pytest

from src.core.embeddings.base import BaseEmbedder
from src.core.ingestion import IngestionPipeline
from src.core.retrieval import BM25Index, QdrantVectorStore
from src.core.storage import SQLiteStore
from src.domains.finance import FinancePlugin


class _DummyEmbedder(BaseEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def dimension(self) -> int:
        return 8

    @property
    def model_name(self) -> str:
        return "dummy-8d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        self.calls += 1
        vecs: List[List[float]] = []
        for t in texts:
            v = [0.0] * 8
            v[0] = 1.0 if "归母净利润" in t else 0.2
            v[1] = 1.0 if "风险" in t else 0.2
            v[2] = float((len(t) % 7) + 1) / 10.0
            vecs.append(v)
        return vecs


def _create_sample_pdf(path: Path, extra_line: str = "") -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 72),
        "星河科技股份有限公司 2026年第三季度报告\n证券代码：688001 证券简称：星河科技\n"
        "公司前三季度营业收入 120.5 亿元，归母净利润 18.6 亿元，经营活动现金流表现稳健。" + extra_line,
        fontname="china-s",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 72),
        "第二节 风险提示\n原材料价格波动与海外汇率变化可能影响公司毛利率表现。",
        fontname="china-s",
        fontsize=11,
    )
    doc.save(str(path))
    doc.close()


@pytest.mark.asyncio
async def test_incremental_ingestion_and_bm25_search(tmp_path: Path):
    pdf_path = tmp_path / "688001_2026-10-28.pdf"
    _create_sample_pdf(pdf_path)

    sqlite_store = SQLiteStore(tmp_path / "test.db")
    vector_store = QdrantVectorStore(path=":memory:", vector_dim=8)
    embedder = _DummyEmbedder()
    plugin = FinancePlugin()

    pipeline = IngestionPipeline(
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        embedder=embedder,
        plugin=plugin,
    )

    try:
        # 1. 首次入库
        r1 = await pipeline.ingest_pdf(pdf_path, skip_structured=True)
        assert r1.status == "indexed"
        assert r1.searchable_chunks >= 2
        assert embedder.calls == 1
        first_qdrant_count = vector_store.count()
        assert first_qdrant_count == r1.searchable_chunks

        # 2. 二次相同文件入库：必须 SHA-256 哈希跳过且 0 embedder 调用
        r2 = await pipeline.ingest_pdf(pdf_path, skip_structured=True)
        assert r2.status == "skipped"
        assert embedder.calls == 1
        assert vector_store.count() == first_qdrant_count

        # 3. 文件更新后重新入库：触发删旧写新
        _create_sample_pdf(pdf_path, extra_line=" 新增研发投入说明。")
        r3 = await pipeline.ingest_pdf(pdf_path, skip_structured=True)
        assert r3.status == "updated"
        assert embedder.calls == 2
        assert vector_store.count() == r3.searchable_chunks

        # 4. 验证 BM25 金融词典分词与检索过滤
        bm25 = BM25Index(user_dict_paths=plugin.get_user_dict_paths())
        bm25.build(sqlite_store.get_searchable_chunks())
        hits = bm25.search("星河科技归母净利润", top_k=3, filters={"stock_code": "688001"})
        assert hits
        assert hits[0].chunk["page_num"] == 1
        assert "归母净利润" in hits[0].chunk["text"]

        # 5. 验证 Qdrant 过滤检索
        q_hits = vector_store.search(
            embedder.embed_query("风险提示"),
            top_k=3,
            filters={"stock_code": "688001", "period": "2026Q3"},
        )
        assert q_hits
    finally:
        vector_store.close()
        sqlite_store.close()
