# -*- coding: utf-8 -*-
"""M9 FastAPI 端到端集成测试：/api/research/* 深度研究审批闭环 + /api/traces Span 瀑布图回传（全 Stub 零费用）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.api.server import create_app
from src.core.config import Settings
from src.core.domain import GeneralPlugin
from src.core.embeddings.base import BaseEmbedder
from src.core.llm.client import LLMResponse, TokenUsage
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore


class _DummyEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "dummy-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.5, 0.5, 0.0, 0.0] for _ in texts]


class _StubResearchLLM:
    """全 Stub LLM：按 system prompt 自动区分 Planner / Synthesizer / 普通对话。"""

    def __init__(self) -> None:
        self.model = "stub-m9"

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **_kwargs: Any,
    ) -> LLMResponse:
        sys_msg = messages[0].get("content", "") if messages else ""
        if "研究规划器" in sys_msg:
            payload = {
                "tasks": [
                    {
                        "query": "核验基数计算",
                        "tool": "python_calculator",
                        "arguments": {"expression": "50 * 2"},
                    },
                    {
                        "query": "校验基础指标计算",
                        "tool": "python_calculator",
                        "arguments": {"expression": "100 + 25"},
                    },
                ]
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                usage=TokenUsage(prompt_tokens=60, completion_tokens=40, total_tokens=100),
                latency_ms=12.0,
                model=self.model,
                finish_reason="stop",
            )
        if "深度研究报告撰写器" in sys_msg:
            return LLMResponse(
                content="### 深度研究结论\n经工具核验，基础计算结果为 125，文档清单已核对完成。",
                usage=TokenUsage(prompt_tokens=120, completion_tokens=80, total_tokens=200),
                latency_ms=18.0,
                model=self.model,
                finish_reason="stop",
            )
        return LLMResponse(
            content="已完成通用问答（结果 125）。",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
            latency_ms=9.0,
            model=self.model,
            finish_reason="stop",
        )

    async def chat_stream_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **_kwargs: Any,
    ):
        yield {"type": "token", "text": "已完成通用问答（结果 125）。"}
        yield {
            "type": "final",
            "response": LLMResponse(
                content="已完成通用问答（结果 125）。",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
                latency_ms=9.0,
                model=self.model,
                finish_reason="stop",
            ),
        }


def _make_client(tmp_path: Path) -> tuple[TestClient, AppContainer]:
    settings = Settings(
        deepseek_api_key="stub-key",
        siliconflow_api_key="",
        embedding_provider="local",
        embedding_dim=4,
        use_rerank_default=False,
        enable_query_rewrite=False,
        storage_dir=tmp_path / "storage",
    )
    store = SQLiteStore(settings.sqlite_path)
    vec = QdrantVectorStore(
        path=settings.qdrant_path,
        collection_name="test_m9_api",
        vector_dim=4,
    )
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vec,
        embedder=_DummyEmbedder(),
        llm_client=_StubResearchLLM(),  # type: ignore[arg-type]
        upload_dir=tmp_path / "uploads",
        plugins={"general": GeneralPlugin()},
    )
    return TestClient(create_app(container)), container


def test_research_api_hitl_approve_and_cancel_and_404(tmp_path: Path):
    client, container = _make_client(tmp_path)
    try:
        with client:
            # 1. 启动深度研究（默认 require_approval=True）→ 停在 waiting_approval
            resp = client.post(
                "/api/research/start",
                json={"question": "核查通用文档并验证数值", "domain": "general", "require_approval": True},
            )
            assert resp.status_code == 200, resp.text
            data = resp.json()
            run_id = data["run_id"]
            assert data["status"] == "waiting_approval"
            assert data["current_node"] == "approval_gate"
            assert len(data["plan"]) == 2
            assert len(data["worker_findings"]) == 2
            assert data["interrupt"] is not None

            # 2. 模拟页面刷新：GET /api/research/{run_id} 可恢复断点卡片
            get_resp = client.get(f"/api/research/{run_id}")
            assert get_resp.status_code == 200
            assert get_resp.json()["status"] == "waiting_approval"

            # 3. 人工批准继续 → Synthesizer 汇总完成
            res_resp = client.post(
                f"/api/research/{run_id}/resume",
                json={"approved": True, "feedback": "请简洁总结"},
            )
            assert res_resp.status_code == 200, res_resp.text
            done = res_resp.json()
            assert done["status"] == "completed"
            assert "125" in done["answer"]
            assert done["grounding"]["unsupported_rate"] == 0.0

            # 4. 已完成的 run 再次 resume 返回 409 Conflict
            dup_resp = client.post(
                f"/api/research/{run_id}/resume",
                json={"approved": True, "feedback": ""},
            )
            assert dup_resp.status_code == 409

            # 5. 拒绝/取消路径
            start2 = client.post(
                "/api/research/start",
                json={"question": "测试取消路径", "domain": "general", "require_approval": True},
            ).json()
            cancel_resp = client.post(
                f"/api/research/{start2['run_id']}/resume",
                json={"approved": False, "feedback": "暂停本次研究"},
            )
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"

            # 6. 不存在的 run_id 与非法 domain 边界
            assert client.get("/api/research/run_nonexistent").status_code == 404
            assert client.post(
                "/api/research/run_nonexistent/resume", json={"approved": True}
            ).status_code == 404
            assert client.post(
                "/api/research/start",
                json={"question": "非法域", "domain": "unknown_domain"},
            ).status_code == 400
    finally:
        import asyncio

        asyncio.run(container.close())


def test_traces_api_exposes_spans_for_waterfall(tmp_path: Path):
    client, container = _make_client(tmp_path)
    try:
        with client:
            chat_resp = client.post(
                "/api/chat/stream",
                json={"question": "请直接回答测试", "domain": "general"},
            )
            assert chat_resp.status_code == 200, chat_resp.text
            assert "event: done" in chat_resp.text

            traces_resp = client.get("/api/traces?limit=10")
            assert traces_resp.status_code == 200
            traces = traces_resp.json()["traces"]
            assert len(traces) >= 1
            assert isinstance(traces[0].get("spans"), list)
            assert len(traces[0]["spans"]) >= 2
            assert any(s.get("kind") == "llm" for s in traces[0]["spans"])
    finally:
        import asyncio

        asyncio.run(container.close())
