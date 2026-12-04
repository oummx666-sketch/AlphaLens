# -*- coding: utf-8 -*-
import json
from typing import Any, List

import httpx

from src.core.config import Settings
from src.core.embeddings import APIEmbedder, LocalBGEEmbedder, create_embedder


class _MockTransport(httpx.BaseTransport):
    def __init__(self) -> None:
        self.batches: List[List[str]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        self.batches.append(inputs)
        data = [
            {"index": i, "embedding": [float(i + 1), 0.5, 0.25, 0.0]}
            for i in range(len(inputs))
        ]
        return httpx.Response(200, json={"data": data})


def test_api_embedder_batches_and_truncates():
    transport = _MockTransport()
    client = httpx.Client(transport=transport)
    embedder = APIEmbedder(
        api_key="test-key",
        dim=4,
        batch_size=2,
        max_chars=10,
        http_client=client,
    )
    vectors = embedder.embed_texts(["a" * 30, "short", "third"])
    assert len(vectors) == 3
    assert len(transport.batches) == 2
    assert len(transport.batches[0][0]) == 10
    assert embedder.dimension == 4
    client.close()


def test_local_embedder_lazy_load_with_mock():
    class _FakeModel:
        def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    called = {"count": 0}

    def loader(model_name: str, device: str) -> Any:
        called["count"] += 1
        return _FakeModel()

    embedder = LocalBGEEmbedder(
        model_name_or_path="BAAI/bge-m3",
        device="cpu",
        dim=4,
        model_loader=loader,
    )
    assert called["count"] == 0
    vecs = embedder.embed_texts(["测试文本"])
    assert called["count"] == 1
    assert vecs == [[0.1, 0.2, 0.3, 0.4]]


def test_create_embedder_factory_switching():
    s_api = Settings(embedding_provider="api", siliconflow_api_key="k", _env_file=None)
    e_api = create_embedder(s_api)
    assert isinstance(e_api, APIEmbedder)

    s_local = Settings(embedding_provider="local", _env_file=None)
    e_local = create_embedder(s_local)
    assert isinstance(e_local, LocalBGEEmbedder)
