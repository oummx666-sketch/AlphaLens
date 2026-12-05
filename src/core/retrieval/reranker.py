# -*- coding: utf-8 -*-
"""可选 Cross-Encoder Reranker 抽象与 API 实现（降级状态与错误原因随返回值传递，无并发覆盖）。"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence

import httpx

logger = logging.getLogger(__name__)


@dataclass
class RerankItem:
    index: int
    score: float
    degraded: bool = False
    error: Optional[str] = None


class BaseReranker(ABC):
    """精排器抽象接口。"""

    @abstractmethod
    def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> List[RerankItem]:
        """对候选文档重排，返回按相关度降序排列且携带降级标记的 RerankItem 列表。"""


class APIReranker(BaseReranker):
    """调用硅基流动 BAAI/bge-reranker-v2-m3 等兼容 Rerank 接口，失败显式标记降级（线程安全无共享写状态）。"""

    def __init__(
        self,
        api_key: str,
        api_url: str = "https://api.siliconflow.cn/v1/rerank",
        model: str = "BAAI/bge-reranker-v2-m3",
        timeout: float = 45.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.api_key = api_key
        self.api_url = api_url
        self.model = model
        self.timeout = timeout
        self._external_client = http_client

    def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> List[RerankItem]:
        if not documents:
            return []
        limit = min(max(1, top_n), len(documents))
        if not self.api_key and self._external_client is None:
            err = "missing_rerank_api_key"
            return [
                RerankItem(index=i, score=0.0, degraded=True, error=err)
                for i in range(limit)
            ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "query": query,
            "documents": [d[:2400] for d in documents],
            "top_n": limit,
        }
        err_msg: Optional[str] = None
        try:
            if self._external_client is not None:
                resp = self._external_client.post(
                    self.api_url, headers=headers, json=payload, timeout=self.timeout
                )
            else:
                with httpx.Client() as client:
                    resp = client.post(
                        self.api_url, headers=headers, json=payload, timeout=self.timeout
                    )
            resp.raise_for_status()
            items = resp.json().get("results", [])
            ranked = [
                RerankItem(
                    index=int(it["index"]),
                    score=float(it.get("relevance_score", 0.0)),
                    degraded=False,
                    error=None,
                )
                for it in items
                if 0 <= int(it.get("index", -1)) < len(documents)
            ]
            if ranked:
                ranked.sort(key=lambda x: -x.score)
                return ranked[:limit]
            err_msg = "empty_rerank_results"
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Reranker 降级为初排顺序: %s", err_msg)

        # 异常安全降级为保持原初排顺序，降级原因随每次返回值独立携带，杜绝并发串扰
        return [
            RerankItem(index=i, score=0.0, degraded=True, error=err_msg)
            for i in range(limit)
        ]
