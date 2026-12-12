# -*- coding: utf-8 -*-
"""AlphaLens 并发压测脚本（M8 全链路异步解阻塞真实前后对比）。

设计要点：
1. 零外部费用：临时 SQLite + DummyEmbedder + 内存 Qdrant + 桩 LLM，全程不触网。
2. 真实阻塞建模：给 SQLite / 向量库的同步调用注入固定毫秒级 I/O 延迟（模拟磁盘与
   Qdrant 网络往返），延迟发生在持锁之前，因此线程池方案能获得真实并行度。
3. 同时采集两类指标：
   - event_loop_lag_p50/p95_ms：由独立协程每 5ms 采样一次自身 sleep 漂移，直接量化
     事件循环被同步调用卡住的程度；
   - 接口 p50/p95/p99 与总吞吐 RPS。
4. 同一脚本、同一参数分别跑在「优化前」与「优化后」代码上，即为公平的前后对比。

用法：
    python scripts/bench_concurrency.py --label before --out eval_reports/m8_bench_before.json
    python scripts/bench_concurrency.py --label after  --out eval_reports/m8_bench_after.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402

from src.api.deps import AppContainer  # noqa: E402
from src.api.server import create_app  # noqa: E402
from src.core.config import Settings  # noqa: E402
from src.core.embeddings.base import BaseEmbedder  # noqa: E402
from src.core.llm.client import LLMResponse, TokenUsage  # noqa: E402
from src.core.retrieval import QdrantVectorStore  # noqa: E402
from src.core.storage import SQLiteStore  # noqa: E402

# 8 类请求的确定性混合比例（每轮 1 次），覆盖读多写少的真实投研工作台流量
REQUEST_KINDS: Sequence[str] = (
    "health",
    "plugins",
    "stats",
    "sessions",
    "documents",
    "traces",
    "job",
    "chat",
)


class _LatencyStore(SQLiteStore):
    """在同步 SQLite 调用前注入固定 I/O 延迟，模拟真实磁盘/DB 往返。"""

    def __init__(self, db_path: str | Path, io_delay_ms: float) -> None:
        self.io_delay_sec = max(0.0, io_delay_ms) / 1000.0
        super().__init__(db_path)

    def _io_delay(self) -> None:
        if self.io_delay_sec:
            time.sleep(self.io_delay_sec)

    # ---- 读路径 ----
    def get_stats(self) -> Dict[str, Any]:
        self._io_delay()
        return super().get_stats()

    def list_documents(self, **kwargs: Any) -> List[Dict[str, Any]]:
        self._io_delay()
        return super().list_documents(**kwargs)

    def list_sessions(self, **kwargs: Any) -> List[Dict[str, Any]]:
        self._io_delay()
        return super().list_sessions(**kwargs)

    def list_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        self._io_delay()
        return super().list_traces(limit=limit)

    def get_ingest_job(self, job_id: str) -> Dict[str, Any] | None:
        self._io_delay()
        return super().get_ingest_job(job_id)

    def get_session(self, session_id: str) -> Dict[str, Any] | None:
        self._io_delay()
        return super().get_session(session_id)

    def get_messages(self, session_id: str, **kwargs: Any) -> List[Dict[str, Any]]:
        self._io_delay()
        return super().get_messages(session_id, **kwargs)

    def get_searchable_chunks(self) -> List[Dict[str, Any]]:
        self._io_delay()
        return super().get_searchable_chunks()

    # ---- 写路径（Agent 链路每次问答都会命中） ----
    def ensure_session(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._io_delay()
        return super().ensure_session(*args, **kwargs)

    def append_message(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._io_delay()
        return super().append_message(*args, **kwargs)

    def save_trace(self, *args: Any, **kwargs: Any) -> str:
        self._io_delay()
        return super().save_trace(*args, **kwargs)


class _LatencyVectorStore(QdrantVectorStore):
    """向量库 count() 注入延迟，模拟 Qdrant 远端往返。"""

    def __init__(self, vector_dim: int, io_delay_ms: float) -> None:
        self.io_delay_sec = max(0.0, io_delay_ms) / 1000.0
        super().__init__(path=":memory:", vector_dim=vector_dim)

    def count(self) -> int:
        if self.io_delay_sec:
            time.sleep(self.io_delay_sec)
        return super().count()


class _DummyEmbedder(BaseEmbedder):
    """零费用确定性 Embedding，避免压测触发外部 API。"""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return f"dummy-{self._dim}d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[0.8, 0.2, 0.1, 0.0][: self._dim] for _ in texts]


class _StubLLM:
    """固定回复的桩 LLM：不发工具调用，直接产出最终答案，专注压测 IO 与调度。"""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            content="压测桩回答：本期营业收入同比增长。",
            usage=TokenUsage(prompt_tokens=120, completion_tokens=24, total_tokens=144),
        )

    async def close(self) -> None:
        return None


def _percentile(samples: Sequence[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
    return round(ordered[idx], 2)


def _summarize(samples: Sequence[float]) -> Dict[str, float]:
    if not samples:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "p50": _percentile(samples, 0.50),
        "p95": _percentile(samples, 0.95),
        "p99": _percentile(samples, 0.99),
        "mean": round(statistics.fmean(samples), 2),
        "max": round(max(samples), 2),
    }


async def _lag_monitor(
    samples: List[float], stop: asyncio.Event, interval_ms: float = 5.0
) -> None:
    """每 5ms 采样一次 sleep 漂移：漂移量即事件循环被同步调用阻塞的真实时长。"""
    loop = asyncio.get_running_loop()
    interval = interval_ms / 1000.0
    while not stop.is_set():
        started = loop.time()
        await asyncio.sleep(interval)
        drift = (loop.time() - started) - interval
        samples.append(max(0.0, drift * 1000.0))


def _build_container(workdir: Path, io_delay_ms: float) -> AppContainer:
    settings = Settings(
        storage_dir=workdir / "storage",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = _LatencyStore(workdir / "bench.db", io_delay_ms)
    vector_store = _LatencyVectorStore(vector_dim=4, io_delay_ms=io_delay_ms)
    container = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vector_store,
        embedder=_DummyEmbedder(4),
        llm_client=_StubLLM(),  # type: ignore[arg-type]
        upload_dir=workdir / "uploads",
    )
    store.create_ingest_job("job_bench_probe", "probe.pdf", "general")
    return container


async def _run(args: argparse.Namespace) -> Dict[str, Any]:
    total_requests = max(len(REQUEST_KINDS), args.requests - args.requests % len(REQUEST_KINDS))
    with tempfile.TemporaryDirectory(prefix="alphalens_bench_") as tmp:
        workdir = Path(tmp)
        container = _build_container(workdir, args.io_delay_ms)
        app = create_app(container=container)
        transport = httpx.ASGITransport(app=app)

        latencies: List[float] = []
        failures: List[str] = []
        lag_samples: List[float] = []
        stop = asyncio.Event()

        async with httpx.AsyncClient(
            transport=transport, base_url="http://bench.local", timeout=120.0
        ) as client:

            async def _hit(kind: str) -> None:
                t0 = time.perf_counter()
                try:
                    if kind == "health":
                        resp = await client.get("/api/health")
                    elif kind == "plugins":
                        resp = await client.get("/api/plugins")
                    elif kind == "stats":
                        resp = await client.get("/api/stats")
                    elif kind == "sessions":
                        resp = await client.get("/api/sessions")
                    elif kind == "documents":
                        resp = await client.get("/api/documents")
                    elif kind == "traces":
                        resp = await client.get("/api/traces")
                    elif kind == "job":
                        resp = await client.get("/api/jobs/job_bench_probe")
                    elif kind == "chat":
                        resp = await client.post(
                            "/api/chat/stream",
                            json={
                                "question": "本期营业收入多少？",
                                "domain": "general",
                            },
                        )
                    else:  # pragma: no cover - 防御性分支
                        raise AssertionError(f"未知请求类型: {kind}")
                    if resp.status_code >= 400:
                        failures.append(f"{kind}:HTTP{resp.status_code}")
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{kind}:{type(exc).__name__}:{exc}")
                finally:
                    latencies.append((time.perf_counter() - t0) * 1000.0)

            # 预热：让连接池、BM25、插件路由完成首次初始化，不计入统计
            for kind in REQUEST_KINDS:
                await _hit(kind)
            latencies.clear()
            failures.clear()

            monitor = asyncio.create_task(_lag_monitor(lag_samples, stop))
            gate = asyncio.Semaphore(args.concurrency)
            started = time.perf_counter()

            async def _worker(kind: str) -> None:
                async with gate:
                    await _hit(kind)

            await asyncio.gather(
                *(
                    _worker(REQUEST_KINDS[i % len(REQUEST_KINDS)])
                    for i in range(total_requests)
                )
            )
            elapsed = time.perf_counter() - started
            stop.set()
            await monitor

        container.vector_store.close()
        container.sqlite_store.close()

    latency_stats = _summarize(latencies)
    lag_stats = _summarize(lag_samples)
    return {
        "label": args.label,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "concurrency": args.concurrency,
            "total_requests": total_requests,
            "request_kinds": list(REQUEST_KINDS),
            "io_latency_ms_per_sync_call": args.io_delay_ms,
            "loop_lag_sample_interval_ms": 5.0,
            "transport": "httpx.ASGITransport (in-process ASGI)",
            "sqlite": "temp file (WAL off, threading.RLock)",
            "vector_store": "qdrant-client :memory:",
            "embedder": "DummyEmbedder(4d)",
            "llm": "StubLLM (no network, no tool calls)",
        },
        "throughput": {
            "wall_time_sec": round(elapsed, 3),
            "rps": round(total_requests / elapsed, 2) if elapsed > 0 else 0.0,
            "succeeded": total_requests - len(failures),
            "failed": len(failures),
            "failure_samples": failures[:5],
        },
        "event_loop_lag_ms": {**lag_stats, "samples": len(lag_samples)},
        "endpoint_latency_ms": latency_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AlphaLens 并发压测（M8 前后对比）")
    parser.add_argument("--label", default="run", help="本次跑批标签，如 before / after")
    parser.add_argument("--concurrency", type=int, default=30, help="并发度")
    parser.add_argument("--requests", type=int, default=240, help="总请求数")
    parser.add_argument(
        "--io-delay-ms", type=float, default=5.0, help="每次同步 I/O 调用注入的延迟(ms)"
    )
    parser.add_argument("--out", default="", help="结果 JSON 落盘路径")
    args = parser.parse_args()

    result = asyncio.run(_run(args))
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    print(payload)
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        print(f"\n[saved] {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
