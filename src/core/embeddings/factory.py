# -*- coding: utf-8 -*-
"""Embedder 工厂函数：按配置在 API 与本地 GPU 之间切换。"""
from __future__ import annotations

from src.core.config import Settings

from .api import APIEmbedder
from .base import BaseEmbedder
from .local import LocalBGEEmbedder


def create_embedder(settings: Settings) -> BaseEmbedder:
    """根据 EMBEDDING_PROVIDER 创建对应 Embedder 实例。"""
    if settings.embedding_provider == "local":
        return LocalBGEEmbedder(
            model_name_or_path=settings.local_embedding_model,
            device=settings.local_embedding_device,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
            max_chars=settings.embedding_max_chars,
        )
    if settings.embedding_provider == "api":
        return APIEmbedder(
            api_key=settings.siliconflow_api_key,
            api_url=settings.embedding_api_url,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
            max_chars=settings.embedding_max_chars,
        )
    raise ValueError(f"不支持的 embedding_provider: {settings.embedding_provider}")
