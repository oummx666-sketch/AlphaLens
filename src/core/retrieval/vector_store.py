# -*- coding: utf-8 -*-
"""基于 Qdrant 的线程安全本地持久化/内存向量库封装。"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)


@dataclass
class VectorHit:
    chunk_id: str
    score: float
    payload: Dict[str, Any]


def chunk_id_to_point_id(chunk_id: str) -> str:
    """确定性将任意字符串 chunk_id 映射为合法 UUID，保证幂等覆盖。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_qdrant_filter(filters: Optional[Dict[str, Any]]) -> Optional[Filter]:
    if not filters:
        return None
    must: List[FieldCondition] = []
    for key, val in filters.items():
        if val is None:
            continue
        if isinstance(val, (list, tuple, set)):
            items = [v for v in val if v is not None]
            if items:
                must.append(FieldCondition(key=key, match=MatchAny(any=items)))
        else:
            must.append(FieldCondition(key=key, match=MatchValue(value=val)))
    return Filter(must=must) if must else None


class QdrantVectorStore:
    """支持本地路径持久化或 ':memory:' 单元测试的线程安全 Qdrant 封装。"""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        collection_name: str = "alphalens_chunks",
        vector_dim: int = 1024,
    ) -> None:
        self.collection_name = collection_name
        self.vector_dim = vector_dim
        self._lock = threading.RLock()
        if path is None or str(path) == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(path))
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_dim, distance=Distance.COSINE
                    ),
                )

    def upsert_points(
        self,
        chunk_ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        payloads: Sequence[Dict[str, Any]],
        batch_size: int = 128,
    ) -> int:
        if not chunk_ids:
            return 0
        if not (len(chunk_ids) == len(vectors) == len(payloads)):
            raise ValueError("chunk_ids、vectors、payloads 长度必须一致")

        points = []
        for cid, vec, payload in zip(chunk_ids, vectors, payloads):
            pl = dict(payload)
            pl["chunk_id"] = cid
            points.append(
                PointStruct(
                    id=chunk_id_to_point_id(cid),
                    vector=list(vec),
                    payload=pl,
                )
            )

        with self._lock:
            for start in range(0, len(points), batch_size):
                self._client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                )
        return len(points)

    def delete_by_doc_id(self, doc_id: str) -> None:
        with self._lock:
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                    )
                ),
            )

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorHit]:
        q_filter = build_qdrant_filter(filters)
        with self._lock:
            resp = self._client.query_points(
                collection_name=self.collection_name,
                query=list(query_vector),
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
        hits: List[VectorHit] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            cid = str(payload.get("chunk_id", pt.id))
            hits.append(VectorHit(chunk_id=cid, score=float(pt.score), payload=payload))
        return hits

    def count(self) -> int:
        with self._lock:
            info = self._client.get_collection(self.collection_name)
            return int(info.points_count or 0)

    def count_by_doc_id(self, doc_id: str) -> int:
        with self._lock:
            resp = self._client.count(
                collection_name=self.collection_name,
                count_filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                ),
                exact=True,
            )
            return int(resp.count or 0)

    def list_doc_ids(self, page_size: int = 256) -> set[str]:
        """扫描 Qdrant 中所有点携带的 doc_id 集合，用于 doctor 反向排查孤儿向量。"""
        doc_ids: set[str] = set()
        with self._lock:
            offset = None
            while True:
                points, next_offset = self._client.scroll(
                    collection_name=self.collection_name,
                    limit=page_size,
                    offset=offset,
                    with_payload=["doc_id"],
                    with_vectors=False,
                )
                for pt in points:
                    payload = pt.payload or {}
                    did = payload.get("doc_id")
                    if did:
                        doc_ids.add(str(did))
                if next_offset is None or not points:
                    break
                offset = next_offset
        return doc_ids

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None  # type: ignore[assignment]
