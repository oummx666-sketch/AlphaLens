# -*- coding: utf-8 -*-
"""基于 jieba + rank_bm25 的线程安全稀疏检索引擎（支持按文档增量更新、自定义词典与元数据过滤）。"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import jieba
from rank_bm25 import BM25Okapi

jieba.setLogLevel(logging.WARNING)

_DEFAULT_STOPWORDS = frozenset(
    {
        "的", "了", "和", "与", "及", "或", "在", "是", "为", "有", "对", "中",
        "将", "于", "按", "被", "从", "向", "把", "并", "等", "也", "都", "而",
        "不", "无", "这", "那", "其", "该", "各", "本", "年", "月", "日", "元",
        "吗", "呢", "啊", "吧", "请问", "多少", "什么", "哪些", "哪个",
    }
)


@dataclass
class BM25Hit:
    chunk_id: str
    score: float
    chunk: Dict[str, Any]


def _match_filters(metadata: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True
    for k, expected in filters.items():
        if expected is None:
            continue
        actual = metadata.get(k)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


class BM25Index:
    """线程安全、支持按文档增量更新分词缓存的 BM25 稀疏检索索引。"""

    def __init__(self, user_dict_paths: Optional[Sequence[str | Path]] = None) -> None:
        self._lock = threading.RLock()
        self._tokenizer = jieba.Tokenizer()
        self._loaded_dicts: set[str] = set()
        if user_dict_paths:
            for p in user_dict_paths:
                self.load_user_dict(p)

        self._chunks: List[Dict[str, Any]] = []
        self._tokenized_corpus: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    def load_user_dict(self, dict_path: str | Path) -> None:
        path = Path(dict_path)
        resolved = str(path.resolve())
        with self._lock:
            if path.exists() and resolved not in self._loaded_dicts:
                self._tokenizer.load_userdict(resolved)
                self._loaded_dicts.add(resolved)

    def tokenize(self, text: str) -> List[str]:
        cleaned = re.sub(
            r"[\s|｜\-—_=+*#`~<>《》【】\[\]()（）{}.,，。、；：？！\"'‘’“”]+",
            " ",
            text or "",
        )
        tokens: List[str] = []
        for tok in self._tokenizer.cut(cleaned, HMM=True):
            t = tok.strip().lower()
            if not t or t in _DEFAULT_STOPWORDS:
                continue
            if len(t) == 1 and not t.isalnum():
                continue
            tokens.append(t)
        return tokens

    def _rebuild_scorer_locked(self) -> None:
        if self._tokenized_corpus:
            bm25 = BM25Okapi(self._tokenized_corpus)
            # 防止极小语料下标准 IDF 为负或 0 导致全命中词无分（Lucene 非负下界平滑）
            bm25.idf = {
                term: max(float(val), 0.05) for term, val in bm25.idf.items()
            }
            self._bm25 = bm25
        else:
            self._bm25 = None

    def build(self, chunks: Iterable[Dict[str, Any]]) -> int:
        """从全量可检索块列表初始化构建 BM25Okapi 索引，返回入库分块条数。"""
        items = [c for c in chunks if c.get("is_searchable", True)]
        tokenized = [self.tokenize(c.get("text", "")) for c in items]
        with self._lock:
            self._chunks = items
            self._tokenized_corpus = tokenized
            self._rebuild_scorer_locked()
            return len(self._chunks)

    def upsert_doc_chunks(
        self, doc_id: str, doc_chunks: Iterable[Dict[str, Any]]
    ) -> int:
        """增量更新单个文档的分块：复用其余文档已有分词结果，仅对变更文档重新分词。"""
        new_items = [c for c in doc_chunks if c.get("is_searchable", True)]
        new_tokens = [self.tokenize(c.get("text", "")) for c in new_items]
        with self._lock:
            kept_chunks: List[Dict[str, Any]] = []
            kept_tokens: List[List[str]] = []
            for ch, toks in zip(self._chunks, self._tokenized_corpus):
                if ch.get("doc_id") != doc_id:
                    kept_chunks.append(ch)
                    kept_tokens.append(toks)
            kept_chunks.extend(new_items)
            kept_tokens.extend(new_tokens)
            self._chunks = kept_chunks
            self._tokenized_corpus = kept_tokens
            self._rebuild_scorer_locked()
            return len(self._chunks)

    def remove_doc(self, doc_id: str) -> int:
        return self.upsert_doc_chunks(doc_id, [])

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[BM25Hit]:
        q_tokens = self.tokenize(query)
        if not q_tokens:
            return []

        with self._lock:
            if self._bm25 is None or not self._chunks:
                return []
            bm25 = self._bm25
            chunks_snapshot = list(self._chunks)

        scores = bm25.get_scores(q_tokens)
        candidates: List[tuple[int, float]] = []
        for idx, sc in enumerate(scores):
            if sc <= 0:
                continue
            chunk = chunks_snapshot[idx]
            meta = dict(chunk.get("metadata", {}))
            meta.setdefault("doc_id", chunk.get("doc_id"))
            meta.setdefault("chunk_type", chunk.get("chunk_type"))
            meta.setdefault("page_num", chunk.get("page_num"))
            if not _match_filters(meta, filters):
                continue
            candidates.append((idx, float(sc)))

        candidates.sort(key=lambda x: -x[1])
        return [
            BM25Hit(
                chunk_id=chunks_snapshot[idx]["chunk_id"],
                score=sc,
                chunk=chunks_snapshot[idx],
            )
            for idx, sc in candidates[:top_k]
        ]
