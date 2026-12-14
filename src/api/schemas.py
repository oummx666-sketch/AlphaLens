# -*- coding: utf-8 -*-
"""FastAPI 请求与响应 Pydantic Schema 定义（领域无关，支持动态插件校验）。"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户提问")
    session_id: Optional[str] = Field(default=None, description="可选会话 ID，用于多轮对话")
    domain: str = Field(default="general", min_length=1, max_length=40, description="领域插件名称")
    mode: Optional[Literal["dense", "bm25", "hybrid", "hybrid_rerank"]] = Field(
        default=None, description="检索模式（省略时遵循 USE_RERANK_DEFAULT 配置）"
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
    plugins: List[str] = Field(default_factory=list)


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


class AsyncUploadResponse(BaseModel):
    job_id: str
    file_name: str
    domain: str
    status: str


class ResearchStartRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="深度研究问题")
    domain: str = Field(default="general", min_length=1, max_length=40, description="领域插件名称")
    session_id: Optional[str] = Field(default=None, description="可选会话 ID")
    mode: Optional[Literal["dense", "bm25", "hybrid", "hybrid_rerank"]] = Field(
        default=None, description="检索模式（省略时遵循 USE_RERANK_DEFAULT 配置）"
    )
    require_approval: bool = Field(
        default=True, description="是否在汇总生成最终报告前触发人工审批暂停"
    )


class ResearchResumeRequest(BaseModel):
    approved: bool = Field(..., description="是否批准继续生成最终研报（False 为取消）")
    feedback: str = Field(default="", max_length=2000, description="可选人工补充意见")


class MemoryCreateRequest(BaseModel):
    domain: str = Field(default="general", min_length=1, max_length=40, description="工作区领域名")
    content: str = Field(..., min_length=1, max_length=2000, description="长期记忆正文")
    category: Literal["fact", "preference", "conclusion", "note"] = Field(
        default="fact", description="记忆分类白名单"
    )
    source_session_id: Optional[str] = Field(default=None, description="可选来源会话 ID")
