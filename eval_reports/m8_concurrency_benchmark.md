# M8 并发压测报告：全链路异步解阻塞前后对比

> 本报告所有数字均来自 `scripts/bench_concurrency.py` 的真实运行输出，原始结果见
> `eval_reports/m8_bench_before.json` 与 `eval_reports/m8_bench_after.json`。
> 未做任何手工修饰或估算。

## 1. 测试方法

### 1.1 为什么要在进程内压测

线上服务是单个 uvicorn 进程 + 单事件循环，瓶颈不在网络栈而在事件循环被同步调用占住。
因此压测使用 `httpx.ASGITransport` 在**同一事件循环内**直接驱动 ASGI 应用，避免网络
栈噪声，能最干净地暴露「同步 I/O 阻塞事件循环」这一根因。

### 1.2 零外部费用

| 组件 | 替身 | 说明 |
| --- | --- | --- |
| LLM | `_StubLLM` | 固定回复、不发工具调用、不联网 |
| Embedding | `_DummyEmbedder(4d)` | 确定性向量，不调用 SiliconFlow |
| 向量库 | `qdrant-client :memory:` | 进程内，不连远端 |
| SQLite | 临时目录下的真实文件库 | 走真实 schema / 真实锁 |
| 上传目录 | 临时目录 | 压测结束即删除 |

全程零 API 计费。

### 1.3 真实阻塞的建模方式

空库上的 SQLite 查询只要几十微秒，无法体现线上「磁盘 + Qdrant 网络往返」的阻塞。
脚本给同步读方法（`get_stats` / `list_documents` / `list_sessions` / `list_traces` /
`get_ingest_job` / `get_session` / `get_messages` / `ensure_session` / `append_message` /
`save_trace`）和 `vector_store.count()` 统一注入**每次 5ms** 的 `time.sleep`，模拟一次
真实 I/O 往返。

关键设计：这段延迟注入在 SQLite 的行锁**之外**，因此它反映的是纯 I/O 等待，线程池方案
能获得真实并行度，不会被锁人为串行化——这使得前后对比是公平的。

### 1.4 负载模型

- 并发度：30（模拟 30 名投研人员同时在线）
- 总请求数：240（30 波 × 8 类请求）
- 请求混合（每轮各 1 次，共 8 类）：
  `/api/health`、`/api/plugins`、`/api/stats`、`/api/sessions`、`/api/documents`、
  `/api/traces`、`/api/jobs/{id}`、`POST /api/chat/stream`
- 其中 chat 会真实写入 sessions / messages / traces，覆盖 Agent 主链路的同步 SQLite 写。
- 预热 1 轮（8 个请求）后清空统计再计时。

### 1.5 两个核心指标

| 指标 | 定义 |
| --- | --- |
| `event_loop_lag_ms` | 独立协程每 5ms `await asyncio.sleep(5ms)` 一次，记录实际耗时与期望值的**漂移量**。漂移量就是事件循环被同步调用占住的真实时长，是最直接的「卡顿」度量。 |
| `endpoint_latency_ms` | 单请求端到端耗时（含排队） |
| `rps` | 总请求数 / 墙钟时间 |

### 1.6 环境

- Windows 11 Pro，Python 3.12.6，16 逻辑核
- FastAPI 0.165.1 / httpx 0.29.0 / openai 3.63.0 / pydantic 2.14.4
- 两次跑批使用同一脚本、同一参数、同一台机器，唯一变量是 `src/api/server.py` 等文件是否已异步化

## 2. 前后对比（同条件，30 并发 × 240 请求）

| 指标 | Before（同步阻塞） | After（to_thread 下沉） | 变化 |
| --- | --- | --- | --- |
| **事件循环卡顿 p95** | **3870.0 ms** | **11.0 ms** | **↓ 99.7%** |
| 事件循环卡顿 p99 | 3870.0 ms | 26.0 ms | ↓ 99.3% |
| 事件循环卡顿均值 | 1293.67 ms | 1.94 ms | ↓ 99.9% |
| 卡顿采样点数 | 3 | 267 | 采样器从「几乎跑不动」恢复到正常节奏 |
| **接口延迟 p95** | **2984.03 ms** | **231.17 ms** | **↓ 92.3%** |
| 接口延迟 p99 | 3689.20 ms | 260.31 ms | ↓ 92.9% |
| 接口延迟均值 | 341.76 ms | 70.66 ms | ↓ 79.3% |
| **总吞吐 RPS** | **61.71** | **354.72** | **↑ 5.7×** |
| 墙钟时间 | 3.889 s | 0.677 s | ↓ 82.6% |
| 成功 / 失败 | 240 / 0 | 240 / 0 | 无失败 |

### 2.1 关于 Before 的「卡顿采样点数 = 3」

这不是采样器写错了，恰恰是**最有力的证据**：在 3.889 秒的压测窗口里，那个只做
`await asyncio.sleep(0.005)` 的协程只被调度了 3 次。事件循环被同步 SQLite / Qdrant
调用整段整段地霸占，连一个只睡 5ms 的协程都排不上队，单次漂移高达 3.87 秒——这正是
线上「一个慢请求把所有人卡住」的成因。

After 的 267 个采样点（0.677s 窗口内）说明调度器恢复健康。

### 2.2 关于 After 的 p50 反而从 6.09ms 升到 44.2ms

这是**排队位置发生转移**，不是回归，必须说清楚：

- Before：事件循环同一时刻只有一个请求在跑，谁抢到循环谁就 6ms 跑完，其余 29 个请求
  在队列里干等 3 秒。p50 很小、p95 爆炸——典型的「少数人快、多数人饿死」。
- After：30 个请求真正同时在途，它们共同排队等待**默认线程池**
  （`asyncio.to_thread` 复用 loop 默认 `ThreadPoolExecutor`，
  本机 16 核 → `min(32, 16+4) = 20` 个 worker）。于是 p50 变成「30 并发 / 20 worker」
  下的真实排队时长，而尾部延迟从 3 秒级塌缩到 240ms 级。

佐证：把并发降到 8（≤ worker 数）重新跑，p50 立刻回到 **15.71ms**、p95 **87.07ms**，
说明剩余排队确实是线程池容量而非事件循环造成的。

**结论：优化把瓶颈从「事件循环」搬到了「线程池容量」，这是正确的方向**——前者会让整
个进程假死（连 /health 都超时），后者只是排队，且可通过调大 executor 线性缓解。

## 3. 本次改动如何消除阻塞

1. `src/api/server.py`：新增 `_offload()`，把 `health` / `list_plugins` / `get_stats` /
   `list_sessions` / `get_session_messages` / `list_documents` / `get_ingest_job` /
   `list_traces` 里的 SQLite 与 `vector_store.count()` 全部经 `asyncio.to_thread` 下沉，
   并受容器级 `io_semaphore` 保护。
2. `_save_upload_with_limit()`：读 socket 保持 `await`，`open/write/close/replace/unlink`
   全部 `asyncio.to_thread`，大文件落盘不再卡事件循环。
3. `upload_document_async`：`create_ingest_job` / `update_ingest_job` 的 job 状态写入下沉线程池。
4. `src/core/agent/loop.py`：`ensure_session`、`load_context`、两次 `append_message`、
   成功/失败两条 `save_trace` 全部 `asyncio.to_thread`。
5. `src/core/agent/tools.py`：`list_documents`、`get_document_by_id`、`get_page_chunks`、
   `plugin.extract_query_filters` 全部 `asyncio.to_thread`。
6. `POST /api/chat/stream`：整轮问答受 `chat_semaphore` 门控；`build_agent` 下沉线程池。
7. `src/api/deps.py`：新增 `io_semaphore(32)` / `llm_semaphore(8)` / `chat_semaphore(16)`
   三道并发闸门。

## 4. 已知边界与后续项

- 剩余排队受 `asyncio.to_thread` 默认执行器容量限制。若要把 30 并发的 p50 压到理论值，
  可在应用启动时 `loop.set_default_executor(ThreadPoolExecutor(max_workers=32))`；
  本次未改，因为它影响全局执行器、超出本任务允许改动的文件范围。
- SQLite 单连接 + `threading.RLock` 决定了写操作本质上仍是串行的；本报告的延迟模型把
  锁内耗时视为微秒级（真实情况），若线上写放大明显，应上 WAL 或换连接池。
- 压测为进程内 ASGI 调用，不含 TCP/TLS 与 uvicorn 协议层开销；线上绝对延迟会更高，但
  前后**相对**变化由事件循环模型决定，结论可直接迁移。

## 5. 复现命令

```bash
# 优化前（回到同步版本后执行）
python scripts/bench_concurrency.py --label before --concurrency 30 --requests 240 --io-delay-ms 5 \
    --out eval_reports/m8_bench_before.json

# 优化后
python scripts/bench_concurrency.py --label after  --concurrency 30 --requests 240 --io-delay-ms 5 \
    --out eval_reports/m8_bench_after.json
```
