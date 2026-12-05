# -*- coding: utf-8 -*-
import json
from pathlib import Path
from typing import Any, List, Sequence

import pymupdf
from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.api.server import create_app
from src.core.config import Settings
from src.core.embeddings.base import BaseEmbedder
from src.core.llm.client import LLMResponse, TokenUsage, ToolCallRequest
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore


class _FakeEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "fake-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[1.0, 0.2, 0.1, 0.0] for _ in texts]


class _FakeLLM:
    def __init__(self) -> None:
        self.step = 0

    async def chat(self, messages: List[dict], **kwargs: Any) -> LLMResponse:
        self.step += 1
        if self.step == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        "call_1",
                        "python_calculator",
                        json.dumps({"expression": "100 + 23.45"}),
                    )
                ],
                usage=TokenUsage(50, 20, 70),
            )
        return LLMResponse(
            content="计算结果为 **123.45**。",
            usage=TokenUsage(80, 30, 110),
        )

    async def close(self) -> None:
        return None


def _make_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "光启未来股份有限公司2026年第三季度报告\n证券代码：688777 证券简称：光启未来\n"
        "前三季度营业收入 88.5 亿元，归母净利润 12.3 亿元。",
        fontname="china-s",
        fontsize=11,
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_api_end_to_end_sse_upload_board_and_traces(tmp_path: Path):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    sqlite_store = SQLiteStore(tmp_path / "api_test.db")
    vector_store = QdrantVectorStore(path=":memory:", vector_dim=4)
    container = AppContainer(
        settings=settings,
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        embedder=_FakeEmbedder(),
        llm_client=_FakeLLM(),  # type: ignore[arg-type]
        upload_dir=tmp_path / "uploads",
    )

    # 预置两条财务指标（其中 1 条缺营收验证 NULL 隔离）
    sqlite_store.conn.executemany(
        """
        INSERT INTO financial_metrics (
            stock_code, period, company_name, report_type,
            revenue_yi, net_profit_yi, extraction_source, source_doc_id, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'rule', 'd1', '2026-12-05')
        """,
        [
            ("000002", "2026Q3", "万科A", "Q3", 1049.99, -239.44),
            ("688777", "2026Q3", "光启未来", "Q3", None, 12.30),
        ],
    )
    sqlite_store.conn.commit()

    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            # 1. 首页与健康检查
            r_idx = client.get("/")
            assert r_idx.status_code == 200
            assert "AlphaLens" in r_idx.text

            r_health = client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            # 2. 上传新 PDF + 二次重复上传验证 SHA-256 哈希跳过
            pdf_bytes = _make_pdf_bytes()
            r_up1 = client.post(
                "/api/documents/upload",
                files={"file": ("688777_2026-10-28.pdf", pdf_bytes, "application/pdf")},
                data={"domain": "finance", "skip_structured": "true"},
            )
            assert r_up1.status_code == 200
            assert r_up1.json()["status"] == "indexed"
            assert r_up1.json()["metadata"]["stock_code"] == "688777"

            r_up2 = client.post(
                "/api/documents/upload",
                files={"file": ("688777_2026-10-28.pdf", pdf_bytes, "application/pdf")},
                data={"domain": "finance", "skip_structured": "true"},
            )
            assert r_up2.status_code == 200
            assert r_up2.json()["status"] == "skipped"

            r_docs = client.get("/api/documents")
            assert r_docs.status_code == 200
            assert r_docs.json()["total"] == 1

            # 3. 多期财务看板（严格 NULL 隔离）
            r_fm = client.get("/api/finance/metrics?period=2026Q3")
            assert r_fm.status_code == 200
            items = {it["stock_code"]: it for it in r_fm.json()["items"]}
            assert items["000002"]["net_margin_pct"] == -22.8
            assert items["688777"]["net_margin_pct"] is None

            # 4. SSE 流式问答验证事件流完整性
            r_sse = client.post(
                "/api/chat/stream",
                json={"question": "帮我算 100 + 23.45", "session_id": "sess_api_1", "domain": "finance"},
            )
            assert r_sse.status_code == 200
            events = []
            for block in r_sse.text.strip().split("\n\n"):
                ev_name = None
                for line in block.splitlines():
                    if line.startswith("event:"):
                        ev_name = line.split(":", 1)[1].strip()
                if ev_name:
                    events.append(ev_name)
            assert "trace_start" in events
            assert "tool_start" in events
            assert "tool_end" in events
            assert "token" in events
            assert events[-1] == "done"

            # 5. 会话历史与 Trace 监控接口
            r_sess = client.get("/api/sessions")
            assert r_sess.status_code == 200
            assert any(s["session_id"] == "sess_api_1" for s in r_sess.json()["sessions"])

            r_msgs = client.get("/api/sessions/sess_api_1/messages")
            assert r_msgs.status_code == 200
            assert len(r_msgs.json()["messages"]) == 2

            r_tr = client.get("/api/traces")
            assert r_tr.status_code == 200
            assert r_tr.json()["total"] == 1
            assert r_tr.json()["traces"][0]["total_tokens"] == 180

            r_st = client.get("/api/stats")
            assert r_st.status_code == 200
            assert r_st.json()["traces_total"] == 1
    finally:
        vector_store.close()
        sqlite_store.close()
