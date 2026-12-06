# -*- coding: utf-8 -*-
"""OpenAI 兼容 API Embedder（默认对接硅基流动 BAAI/bge-m3）。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import List, Optional, Sequence

import httpx

from .base import BaseEmbedder


class APIEmbedder(BaseEmbedder):
    """通过 HTTP API 批量计算文本向量，支持自动截断、分批并发与指数退避重试。"""

    def __init__(
        self,
        api_key: str,
        api_url: str = "https://api.siliconflow.cn/v1/embeddings",
        model: str = "BAAI/bge-m3",
        dim: int = 1024,
        batch_size: int = 24,
        max_chars: int = 2400,
        timeout: float = 60.0,
        max_retries: int = 4,
        max_workers: int = 4,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.api_key = api_key
        self.api_url = api_url
        self._model = model
        self._dim = dim
        self.batch_size = max(1, batch_size)
        self.max_chars = max(1, max_chars)
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_workers = max(1, max_workers)
        self._external_client = http_client

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model

    def _prepare_text(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return " "
        if len(cleaned) > self.max_chars:
            return cleaned[: self.max_chars]
        return cleaned

    def _embed_batch(self, client: httpx.Client, batch: List[str]) -> List[List[float]]:
        if not self.api_key and self._external_client is None:
            raise RuntimeError("未配置 SILICONFLOW_API_KEY，无法调用 API Embedder")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self._model, "input": batch}

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = client.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) or (
                    resp.status_code == 400 and attempt < 2
                ):
                    raise httpx.HTTPStatusError(
                        f"可重试状态码 {resp.status_code}: {resp.text[:240]}",
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"Embedding API 错误 {resp.status_code}: {resp.text[:240]}",
                        request=resp.request,
                        response=resp,
                    )
                data = resp.json().get("data", [])
                data_sorted = sorted(data, key=lambda x: x.get("index", 0))
                return [item["embedding"] for item in data_sorted]
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (
                    400,
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 400 and attempt >= 2:
                    raise
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                time.sleep(min(8.0, 1.5 * (2 ** attempt)))

        assert last_err is not None
        raise last_err

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []

        prepared = [self._prepare_text(t) for t in texts]
        batches = [
            prepared[i : i + self.batch_size]
            for i in range(0, len(prepared), self.batch_size)
        ]

        if self._external_client is not None:
            results: List[List[float]] = []
            for b in batches:
                results.extend(self._embed_batch(self._external_client, b))
            return results

        if len(batches) == 1 or self.max_workers <= 1:
            results = []
            with httpx.Client() as client:
                for b in batches:
                    results.extend(self._embed_batch(client, b))
            return results

        # 多批次并发请求并严格保持原始顺序
        def _worker(batch_items: List[str]) -> List[List[float]]:
            with httpx.Client() as client:
                return self._embed_batch(client, batch_items)

        results = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(batches))) as pool:
            for vec_batch in pool.map(_worker, batches):
                results.extend(vec_batch)
        return results
