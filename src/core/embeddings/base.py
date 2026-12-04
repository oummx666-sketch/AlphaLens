# -*- coding: utf-8 -*-
"""Embedding 抽象基类。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Sequence


class BaseEmbedder(ABC):
    """统一向量编码接口，屏蔽 API 与本地 GPU 实现差异。"""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """返回向量维度，例如 BGE-M3 为 1024。"""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """返回模型名称标识。"""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """批量将文本列表编码为向量列表。"""

    def embed_query(self, text: str) -> List[float]:
        """编码单条查询文本。"""
        vectors = self.embed_texts([text])
        if not vectors:
            raise RuntimeError("embed_texts 返回空列表")
        return vectors[0]
