# -*- coding: utf-8 -*-
"""全局统一配置（基于 pydantic-settings）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ensure_utf8_stdout() -> None:
    """在 Windows 控制台下安全配置 UTF-8 输出，兼容 pytest 捕获。"""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


class Settings(BaseSettings):
    """AlphaLens 统一配置对象，支持环境变量与项目根目录 .env 覆盖。"""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM 配置
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    llm_base_url: str = Field(default="https://api.deepseek.com", alias="LLM_BASE_URL")
    llm_model: str = Field(default="deepseek-chat", alias="LLM_MODEL")
    llm_timeout_seconds: float = Field(default=120.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")

    # Embedding 配置
    embedding_provider: Literal["api", "local"] = Field(
        default="api", alias="EMBEDDING_PROVIDER"
    )
    siliconflow_api_key: str = Field(default="", alias="SILICONFLOW_API_KEY")
    embedding_api_url: str = Field(
        default="https://api.siliconflow.cn/v1/embeddings", alias="EMBEDDING_API_URL"
    )
    embedding_model: str = Field(default="BAAI/bge-m3", alias="EMBEDDING_MODEL")
    embedding_batch_size: int = Field(default=24, alias="EMBEDDING_BATCH_SIZE")
    embedding_dim: int = Field(default=1024, alias="EMBEDDING_DIM")
    embedding_max_chars: int = Field(default=2400, alias="EMBEDDING_MAX_CHARS")

    # 本地 GPU Embedding 配置
    local_embedding_model: str = Field(
        default="BAAI/bge-m3", alias="LOCAL_EMBEDDING_MODEL"
    )
    local_embedding_device: str = Field(
        default="auto", alias="LOCAL_EMBEDDING_DEVICE"
    )

    # Reranker 与混合检索配置
    rerank_api_url: str = Field(
        default="https://api.siliconflow.cn/v1/rerank", alias="RERANK_API_URL"
    )
    rerank_model: str = Field(
        default="BAAI/bge-reranker-v2-m3", alias="RERANK_MODEL"
    )
    use_rerank_default: bool = Field(default=False, alias="USE_RERANK_DEFAULT")
    rrf_k: int = Field(default=60, alias="RRF_K")

    # Agent 与多轮记忆配置
    agent_max_steps: int = Field(default=6, alias="AGENT_MAX_STEPS")
    memory_window_turns: int = Field(default=6, alias="MEMORY_WINDOW_TURNS")
    enable_query_rewrite: bool = Field(default=False, alias="ENABLE_QUERY_REWRITE")

    # API 安全与性能配置
    max_upload_mb: int = Field(default=100, alias="MAX_UPLOAD_MB")
    cors_origins: str = Field(
        default="http://127.0.0.1:8000,http://localhost:8000",
        alias="CORS_ORIGINS",
    )
    sql_query_timeout_seconds: float = Field(
        default=2.0, alias="SQL_QUERY_TIMEOUT_SECONDS"
    )

    # 存储路径配置
    storage_dir: Path = Field(
        default=PROJECT_ROOT / "storage", alias="ALPHALENS_STORAGE_DIR"
    )
    qdrant_collection: str = Field(
        default="alphalens_chunks", alias="QDRANT_COLLECTION"
    )

    @property
    def sqlite_path(self) -> Path:
        return self.storage_dir / "alphalens.db"

    @property
    def qdrant_path(self) -> Path:
        return self.storage_dir / "qdrant"

    def ensure_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)


def get_settings(**overrides: object) -> Settings:
    """加载配置实例，支持测试或 CLI 传入覆盖参数。"""
    return Settings(**overrides)
