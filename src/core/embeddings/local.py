# -*- coding: utf-8 -*-
"""本地 GPU Embedding 实现（基于 sentence-transformers + PyTorch CUDA）。"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

from .base import BaseEmbedder


class LocalBGEEmbedder(BaseEmbedder):
    """使用本地 RTX GPU 或 CPU 推理 BGE-M3 等开源向量模型，延迟加载避免启动开销。"""

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-m3",
        device: str = "auto",
        dim: int = 1024,
        batch_size: int = 32,
        max_chars: int = 2400,
        use_fp16: bool = True,
        model_loader: Optional[Any] = None,
    ) -> None:
        self._model_name = model_name_or_path
        self._device_pref = device
        self._dim = dim
        self.batch_size = max(1, batch_size)
        self.max_chars = max(200, max_chars)
        self.use_fp16 = use_fp16
        self._model_loader = model_loader
        self._model: Optional[Any] = None

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def _resolve_device(self) -> str:
        if self._device_pref != "auto":
            return self._device_pref
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_loader is not None:
            self._model = self._model_loader(self._model_name, self._resolve_device())
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "未安装 sentence-transformers，请执行 pip install sentence-transformers "
                "或将 EMBEDDING_PROVIDER 设为 api。"
            ) from exc

        device = self._resolve_device()
        model_kwargs = {}
        if device.startswith("cuda") and self.use_fp16:
            import torch

            model_kwargs["torch_dtype"] = torch.float16

        self._model = SentenceTransformer(
            self._model_name,
            device=device,
            model_kwargs=model_kwargs or None,
        )
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        prepared = [
            ((t or "").strip()[: self.max_chars] or " ")
            for t in texts
        ]
        model = self._ensure_model()
        encoded = model.encode(
            prepared,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [
            row.tolist() if hasattr(row, "tolist") else [float(x) for x in row]
            for row in encoded
        ]
