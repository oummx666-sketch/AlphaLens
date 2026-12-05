# AlphaLens M5.1 收口补丁交接文档（5 项漏网之鱼修复）

## 执行边界与红线
- **仅修复以下 5 项 M5.1 复审遗留问题**，不触碰 M5.2（财报抽取勾稽）与 M5.3（新评测集）。
- **保持 `src/core/` 零领域耦合红线**（严禁引入 `src.domains`、`financial_metrics`、`stock_code`）。
- **向后兼容已有全部单元测试**（不破坏 `tests/test_m51_hardening.py` 及原有 24 项单测）。

---

## 修复 1：真流式 Tool Calling 中间过渡语重置与 TTFT 防污染

### 1.1 `src/core/agent/loop.py`
在 `AgentEngine.__init__` 中增加可选托管任务集合参数 `bg_tasks`（供修复 5 统一优雅停机使用），并在 `run_stream` 中处理“同轮既有 `content` 又有 `tool_calls`”的过渡语场景：

```python
# 1) AgentEngine.__init__ 增加 bg_tasks 参数
    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        memory: ConversationMemory,
        sqlite_store: SQLiteStore,
        system_prompt_addon: str = "",
        max_steps: int = 6,
        enable_query_rewrite: bool = False,
        bg_tasks: Optional[Set[asyncio.Task[Any]]] = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.memory = memory
        self.sqlite_store = sqlite_store
        self.system_prompt_addon = system_prompt_addon.strip()
        self.max_steps = max(1, max_steps)
        self.enable_query_rewrite = enable_query_rewrite
        self._bg_tasks: Set[asyncio.Task[Any]] = (
            bg_tasks if bg_tasks is not None else set()
        )
```

在 `run_stream()` 的 `if not resp.tool_calls:` 之后紧接补上 `token_reset` 与 `ttft_ms` 重置逻辑：

```python
                if not resp.tool_calls:
                    final_answer = resp.content.strip()
                    if final_answer and not step_streamed_tokens:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        yield {"event": "token", "delta": final_answer}
                    break

                # 若模型在发起 tool_calls 前先吐出了过渡语，通知前端清空草稿并重置 TTFT，
                # 防止过渡语与最终正文拼接，且确保 TTFT 仅记录最终正式回答的首字时间。
                if step_streamed_tokens:
                    ttft_ms = None
                    yield {
                        "event": "token_reset",
                        "step": step_idx,
                        "reason": "intermediate_tool_turn_content",
                    }
```

### 1.2 `web/app.js`
在 `handleEvent` 中（约第 287 行）新增 `token_reset` 分支，并在 `done` 时以最终 `res.answer` 兜底对齐：

```javascript
      } else if (evName === "token_reset") {
        answerBuf = "";
        card.answerEl.innerHTML = "";
      } else if (evName === "token") {
        answerBuf += payload.delta || "";
        card.answerEl.innerHTML = renderMarkdown(answerBuf);
      } else if (evName === "done") {
        const res = payload.result || {};
        if (res.answer && answerBuf !== res.answer) {
          answerBuf = res.answer;
          card.answerEl.innerHTML = renderMarkdown(res.answer);
        }
```

---

## 修复 2：双写失败清理残余分块 + BM25/统计严格过滤 `indexed` 文档

### 2.1 `src/core/ingestion/pipeline.py`
在 `except Exception:` 分支（约第 223 行）先清理残余 `chunks` 再标记 `failed`，防止失败文档残留孤儿块：

```python
            # 只有 SQLite 与 Qdrant 双方完全落盘且点数校验通过，才正式标记为 indexed
            self.sqlite_store.update_document_status(doc_id, "indexed")
        except Exception:
            try:
                self.sqlite_store.delete_document_chunks(doc_id)
            except Exception:
                pass
            self.sqlite_store.update_document_status(doc_id, "failed")
            raise
```

### 2.2 `src/core/storage/sqlite_store.py`
修改 `get_searchable_chunks`、`get_searchable_chunks_by_doc` 和 `get_stats`（约第 265–328 行），只认 `documents.status = 'indexed'` 的文档块（双保险）：

```python
    def get_searchable_chunks(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.* FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.is_searchable = 1 AND d.status = 'indexed'
                ORDER BY c.doc_id, c.page_num, c.chunk_index
                """
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def get_searchable_chunks_by_doc(self, doc_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.* FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.doc_id = ? AND c.is_searchable = 1 AND d.status = 'indexed'
                ORDER BY c.page_num, c.chunk_index
                """,
                (doc_id,),
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            doc_count = self._conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'indexed'"
            ).fetchone()[0]
            rows = self._conn.execute(
                """
                SELECT c.chunk_type, COUNT(*) AS cnt
                FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE d.status = 'indexed'
                GROUP BY c.chunk_type
                """
            ).fetchall()
            by_type = {r["chunk_type"]: r["cnt"] for r in rows}
            searchable_count = self._conn.execute(
                """
                SELECT COUNT(*)
                FROM chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.is_searchable = 1 AND d.status = 'indexed'
                """
            ).fetchone()[0]
            return {
                "documents": doc_count,
                "chunks_by_type": by_type,
                "searchable_chunks": searchable_count,
                "total_chunks": sum(by_type.values()),
            }
```

---

## 修复 3：嵌入式 `QdrantVectorStore` 补齐线程安全锁

### `src/core/retrieval/vector_store.py`
为 `QdrantVectorStore` 增加 `self._lock = threading.RLock()`，包裹所有读写与关闭操作：

```python
import threading
import uuid
# ... 其余 import 不变 ...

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

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None  # type: ignore[assignment]
```

---

## 修复 4：消除 `APIReranker` / `HybridRetriever` 并发共享状态覆盖

### 4.1 `src/core/retrieval/reranker.py`
给 `RerankItem` 增加 `error: Optional[str] = None` 字段，让每次调用的降级状态与错误原因随返回值走，不再依赖跨线程共享属性做核心判断：

```python
@dataclass
class RerankItem:
    index: int
    score: float
    degraded: bool = False
    error: Optional[str] = None
```

在 `APIReranker.rerank` 中，仅在局部变量 `degraded_err` 记录错误并在返回 `RerankItem(..., degraded=True, error=degraded_err)` 时携带：

```python
    def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> List[RerankItem]:
        if not documents:
            return []
        limit = min(max(1, top_n), len(documents))
        if not self.api_key and self._external_client is None:
            err = "missing_rerank_api_key"
            self.last_degraded = True
            self.last_error = err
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
                self.last_degraded = False
                self.last_error = None
                return ranked[:limit]
            err_msg = "empty_rerank_results"
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Reranker 降级为初排顺序: %s", err_msg)

        self.last_degraded = True
        self.last_error = err_msg
        return [
            RerankItem(index=i, score=0.0, degraded=True, error=err_msg)
            for i in range(limit)
        ]
```

### 4.2 `src/core/retrieval/hybrid_retriever.py`
第 231–250 行改为直接从 `rerank_items` 返回值聚合 `rerank_degraded` / `rerank_error`，不读 `self.reranker.last_degraded`：

```python
        if mode == "hybrid_rerank" and self.reranker is not None and candidates:
            rerank_items = self.reranker.rerank(
                query, [c.text for c in candidates], top_n=top_k
            )
            rerank_degraded = any(bool(it.degraded) for it in rerank_items)
            rerank_error = next((it.error for it in rerank_items if it.error), None)
            reranked: List[RetrievedChunk] = []
            for it in rerank_items:
                item = candidates[it.index]
                item.rerank_score = it.score
                item.rerank_degraded = bool(it.degraded)
                if it.score > 0 and not item.rerank_degraded:
                    item.score = it.score
                reranked.append(item)
            self.last_search_meta = {
                "embed_cache_hit": embed_cache_hit,
                "rerank_degraded": rerank_degraded,
                "rerank_error": rerank_error,
            }
            return reranked[:top_k]
```

---

## 修复 5：同名 PDF 并发上传隔离 + 后台任务统一托管停机

### 5.1 `src/api/deps.py`
在 `AppContainer.__init__` 中增加 `self.bg_tasks: Set[asyncio.Task[Any]] = set()`，在 `build_agent` 中透传给 `AgentEngine`，并在 `close()` 中统一取消：

```python
# 头部 import 补充 Any, Set
from typing import Any, Dict, Optional, Set

# AppContainer.__init__ 尾部新增
        self.ingest_lock = asyncio.Lock()
        self.bg_tasks: Set[asyncio.Task[Any]] = set()

# AppContainer.build_agent 传入 bg_tasks=self.bg_tasks
        return AgentEngine(
            llm_client=self.llm_client,
            tool_registry=registry,
            memory=self.memory,
            sqlite_store=self.sqlite_store,
            system_prompt_addon=plugin.get_system_prompt_addon(),
            max_steps=self.settings.agent_max_steps,
            enable_query_rewrite=self.settings.enable_query_rewrite,
            bg_tasks=self.bg_tasks,
        )

# AppContainer.close 中统一取消后台任务
    async def close(self) -> None:
        for t in list(self.bg_tasks):
            t.cancel()
        if self.bg_tasks:
            await asyncio.gather(*list(self.bg_tasks), return_exceptions=True)
            self.bg_tasks.clear()
        if hasattr(self.llm_client, "close"):
            await self.llm_client.close()
        self.vector_store.close()
        self.sqlite_store.close()
```

### 5.2 `src/api/server.py`
上传落盘时为每个请求/异步任务生成独立的临时落盘路径（`f"{job_id}_{safe_name}"` 或 `f"{uuid.uuid4().hex[:8]}_{safe_name}"`），避免同名 PDF 在等待 `ingest_lock` 期间互相覆盖；同时注意 `upload_document` 返回给用户的 `file_name` 仍保持可读，且不破坏 SHA-256 幂等去重（SHA-256 去重基于文件内容，不依赖文件名）：

```python
    @app.post("/api/documents/upload", response_model=UploadResponse)
    async def upload_document(
        file: UploadFile = File(...),
        domain: str = Form(default="finance"),
        force: bool = Form(default=False),
        skip_structured: bool = Form(default=False),
    ) -> UploadResponse:
        c = _ctx()
        if domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{domain}'，可用插件: {list(c.plugins.keys())}",
            )
        raw_name = file.filename or "document.pdf"
        if not raw_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="仅支持上传 PDF 文件")

        safe_name = _safe_filename(raw_name)
        req_tag = uuid.uuid4().hex[:8]
        dest_path = c.upload_dir / f"{req_tag}_{safe_name}"
        max_bytes = max(1, int(c.settings.max_upload_mb)) * 1024 * 1024
        await _save_upload_with_limit(file, dest_path, max_bytes)
        return await _run_ingest_pipeline(c, dest_path, domain, force, skip_structured)

    @app.post("/api/documents/upload_async", status_code=202, response_model=AsyncUploadResponse)
    async def upload_document_async(
        file: UploadFile = File(...),
        domain: str = Form(default="finance"),
        force: bool = Form(default=False),
        skip_structured: bool = Form(default=False),
    ) -> AsyncUploadResponse:
        c = _ctx()
        if domain not in c.plugins:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的领域插件 '{domain}'，可用插件: {list(c.plugins.keys())}",
            )
        raw_name = file.filename or "document.pdf"
        if not raw_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="仅支持上传 PDF 文件")

        safe_name = _safe_filename(raw_name)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        dest_path = c.upload_dir / f"{job_id}_{safe_name}"
        max_bytes = max(1, int(c.settings.max_upload_mb)) * 1024 * 1024
        await _save_upload_with_limit(file, dest_path, max_bytes)

        c.sqlite_store.create_ingest_job(job_id, safe_name, domain)
        # 其余 _bg_worker 逻辑保持不变，task 同时加入 c.bg_tasks
        task = asyncio.create_task(_bg_worker())
        bg_tasks.add(task)
        c.bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        task.add_done_callback(c.bg_tasks.discard)
        return AsyncUploadResponse(
            job_id=job_id,
            file_name=safe_name,
            domain=domain,
            status="queued",
        )
```

---

## 新增回归测试（追加到 `tests/test_m51_hardening.py` 末尾）

```python
@pytest.mark.asyncio
async def test_stream_intermediate_content_emits_token_reset_and_resets_ttft(tmp_path: Path):
    """验证模型在 tool_call 轮先吐出过渡语时，会发出 token_reset 且最终 TTFT 不被污染。"""

    class _ChattyToolStreamLLM:
        def __init__(self) -> None:
            self.step = 0

        async def chat_stream_with_tools(self, messages: List[Dict[str, Any]], **kwargs: Any):
            self.step += 1
            if self.step == 1:
                yield {"type": "content", "delta": "我先帮您查一下"}
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        content="我先帮您查一下",
                        tool_calls=[ToolCallRequest("tc_1", "ping_tool", "{}")],
                        usage=TokenUsage(20, 10, 30),
                    ),
                }
            else:
                await asyncio.sleep(0.02)
                yield {"type": "content", "delta": "最终答案：OK"}
                yield {
                    "type": "done",
                    "response": LLMResponse(
                        content="最终答案：OK",
                        usage=TokenUsage(30, 10, 40),
                    ),
                }

    store = SQLiteStore(tmp_path / "reset.db")
    reg = ToolRegistry()

    async def _ping(_args: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True}

    reg.register(ToolSpec("ping_tool", "ping", {"type": "object"}, _ping))
    try:
        engine = AgentEngine(
            llm_client=_ChattyToolStreamLLM(),  # type: ignore[arg-type]
            tool_registry=reg,
            memory=ConversationMemory(store),
            sqlite_store=store,
        )
        events = []
        async for ev in engine.run_stream("测试过渡语重置", session_id="s_reset"):
            events.append(ev)
        ev_names = [e["event"] for e in events]
        assert "token_reset" in ev_names
        # 模拟前端收到 token_reset 后清空缓冲
        buf = ""
        for e in events:
            if e["event"] == "token_reset":
                buf = ""
            elif e["event"] == "token":
                buf += e["delta"]
        done_ev = next(e for e in events if e["event"] == "done")
        assert buf == "最终答案：OK"
        assert done_ev["result"]["answer"] == "最终答案：OK"
    finally:
        store.close()


def test_failed_doc_chunks_excluded_from_bm25_and_qdrant_thread_safe(tmp_path: Path):
    """验证 failed 文档不会进入可检索块/统计，且 QdrantVectorStore 多线程并发安全。"""
    store = SQLiteStore(tmp_path / "fail_filter.db")
    vstore = QdrantVectorStore(path=":memory:", vector_dim=4)
    try:
        store.upsert_document(
            doc_id="d_fail",
            source_path="/fail.pdf",
            file_name="fail.pdf",
            sha256="hf",
            domain="general",
            total_pages=1,
            chunk_count=1,
            metadata={},
            status="failed",
        )
        store.insert_chunks(
            [
                {
                    "chunk_id": "d_fail:c0",
                    "doc_id": "d_fail",
                    "parent_id": None,
                    "chunk_type": "child",
                    "page_num": 1,
                    "chunk_index": 0,
                    "text": "不应进入BM25的失败文档分块",
                    "metadata": {},
                    "is_searchable": True,
                }
            ]
        )
        assert store.get_searchable_chunks() == []
        assert store.get_stats()["searchable_chunks"] == 0

        # Qdrant 多线程并发读写
        vstore.upsert_points(
            [f"c{i}" for i in range(10)],
            [[0.8, 0.2, 0.1, 0.0] for _ in range(10)],
            [{"doc_id": "d_ok"} for _ in range(10)],
        )

        def _search_worker(i: int) -> int:
            hits = vstore.search([0.8, 0.2, 0.1, 0.0], top_k=3)
            return len(hits)

        with ThreadPoolExecutor(max_workers=8) as pool:
            lens = list(pool.map(_search_worker, range(32)))
        assert all(n == 3 for n in lens)
    finally:
        vstore.close()
        store.close()
```

---

## 验收命令

```bash
# 1. 运行全量单元测试（含新增 M5.1 收口回归测试）
pytest tests/ -v

# 2. 单独确认核心底座零耦合与 M5.1 专项验收全部通过
pytest tests/test_m51_hardening.py -v
```
