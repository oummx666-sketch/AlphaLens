# -*- coding: utf-8 -*-
"""FastAPI 请求与响应 Pydantic Schema 定义。"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户提问")
    session_id: Optional[str] = Field(default=None, description="可选会话 ID，用于多轮对话")
    domain: Literal["finance", "general"] = Field(default="finance", description="领域插件")
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = Field(
        default="hybrid", description="检索模式"
    )


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str = "AlphaLens"
    llm_model: str
    embedding_provider: str
    embedding_model: str
    documents: int
    searchable_chunks: int
    qdrant_points: int


class UploadResponse(BaseModel):
    doc_id: str
    file_name: str
    status: str
    sha256: str
    total_pages: int
    total_chunks: int
    searchable_chunks: int
    elapsed_ms: float
    metadata: Dict[str, Any] = Field(default_factory=dict)
    plugin_result: Dict[str, Any] = Field(default_factory=dict)
