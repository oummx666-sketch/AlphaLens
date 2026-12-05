# AlphaLens · 多期财报混合检索与多步投研 Agent 平台

**AlphaLens** 是一个面向 A 股多期上市公司定期报告（年报 / 季报）的工程级 **RAG 引擎 + 原生 Function Calling 多步规划 Agent 平台**。

项目刻意不依赖 LangChain / LlamaIndex 等黑盒编排框架，采用 **「100% 领域无关通用底座 (`src/core/`) + 可插拔垂直领域插件 (`src/domains/`)」** 架构，完整落地了从 PDF 表格保真解析、SHA-256 幂等增量入库、Qdrant + BM25 + RRF 混合检索（含 Parent-Child 上下文回溯）、多轮记忆与 Query 改写、原生并行 Tool Calling、FastAPI 异步 SSE 流式服务、全链路 Trace 监控到无泄露离线消融评测的完整闭环。

---

## 核心特性

- **通用底座与领域插件解耦**：`src/core/` 零金融硬编码；金融分词词典、动态财报元数据识别、多期财务指标抽取及安全工具全部收敛在 `src/domains/finance/`，替换插件即可复用到医疗指南、法律合同或技术文档库。
- **高鲁棒 PDF 表格保真解析与动态增量入库**：
  - 支持任意新 PDF 拖拽上传或 CLI 批量导入，基于 **SHA-256 哈希幂等去重**与删旧写新；
  - 表格 `bbox` 正文防重、跨页续表表头继承、错位标点数字还原、**分层解析加速**（短文档全页抽表，300 页超大年报前 45 页精细抽表 + 尾页全量高速文本入库）；
  - **子进程崩溃隔离 + CPU 低优先级/核数限流**：彻底防止畸形 PDF 触发 PyMuPDF 底层 C 段错误击穿 FastAPI 主进程，崩溃自动降级纯文本解析。
- **双模式 Embedding 抽象（API / Local GPU 无缝切换）**：
  - 统一 `BaseEmbedder` 接口，通过 `.env` 的 `EMBEDDING_PROVIDER` 一键切换云端 OpenAI 兼容 API（如硅基流动 `BAAI/bge-m3`）或本地 PyTorch CUDA `fp16` 推理（`LocalBGEEmbedder`），兼顾零显存轻量部署与私有化/大批量离线降本。
- **真混合检索（Dense + BM25 + RRF + Parent-Child + 可选 Reranker）**：
  - Qdrant 持久化向量库 + `jieba`（领域词典）+ `BM25Okapi` 倒排稀疏检索 + RRF 融合 + **Parent(1200)-Child(450) 父块上下文回溯去重** + Query Embedding LRU 缓存 + 可选 Cross-Encoder Rerank（异常自动降级）。
- **手写原生 Function Calling 多步规划 Agent 与多轮记忆**：
  - 依托 SQLite `sessions`/`messages` 实现滑动窗口、滚动摘要压缩与**多轮指代消解 Query 改写**；
  - `asyncio.gather` 同轮并行工具调用、错误带 Schema 回传自纠错、`max_steps` 防死循环收敛；
  - 金融安全工具组：**只读 SQLite 三道安全闸门**（语法白名单 + `mode=ro` 物理只读 + 行数截断）与 **AST 安全数学计算器**（严禁 `eval`，彻底消除大模型算术幻觉）。
- **异步 SSE 流式前后端与可观测性**：
  - FastAPI 异步后端（`POST /api/chat/stream` SSE 实时推送改写/工具轨迹/Token）+ 零构建原生单页前端（含双向负值柱状图财务看板、拖拽上传与 P95/Token/成本 Trace 监控台）。

---

## 系统架构

### 1. 分层架构图

```mermaid
flowchart TD
    UI["原生单页前端 web/ (SSE流式问答 · 多期看板 · 拖拽上传 · Trace监控)"] --> API["FastAPI 异步服务 src/api/ (AppContainer · ingest_lock · SSE)"]
    API --> MEM["ConversationMemory (SQLite sessions/messages · 滑动窗口 · Query改写)"]
    API --> ING["IngestionPipeline (SHA-256幂等 · 分层表格保真 · 子进程防崩 · Parent-Child)"]
    API --> AGENT["AgentEngine 原生 Function Calling 多步循环 (asyncio.gather · max_steps)"]

    ING --> EMB["BaseEmbedder 工厂 (API BGE-M3 / Local CUDA fp16)"]
    ING --> QDRANT["Qdrant 本地持久化向量库"]
    ING --> SQLITE["SQLite (documents / chunks / traces)"]
    ING --> FIN_EXT["FinancePlugin 多期财务抽取 (规则优先 + 门控 + LLM JSON 兜底)"]
    FIN_EXT --> FIN_DB["SQLite financial_metrics (stock_code, period)"]

    AGENT --> T1["rag_search (Qdrant + BM25 + RRF + Parent回溯 + 可选Rerank)"]
    AGENT --> T2["list_documents (动态感知库内文档范围)"]
    AGENT --> T3["query_financial_sql (三道安全闸门 · 物理只读)"]
    AGENT --> T4["python_calculator (AST 安全求值 · 禁 eval)"]

    T1 --> QDRANT
    T1 --> SQLITE
    T3 --> FIN_DB
```

### 2. 多步规划与并发工具调用时序

```mermaid
sequenceDiagram
    participant U as 用户/前端
    participant S as FastAPI SSE
    participant M as Memory & Rewriter
    participant A as AgentEngine (DeepSeek)
    participant T as Tools (SQL / RAG / Calc)

    U->>S: POST /api/chat/stream (question, session_id)
    S->>M: 读取会话历史 & 必要时指代消解改写
    M-->>S: event: query_rewritten
    S->>A: Step 1 规划（附 4 个工具 Schema）
    A->>T: 并行并发执行 query_financial_sql + rag_search
    T-->>S: event: tool_start / tool_end (含耗时与结果摘要)
    T-->>A: role="tool" 结构化结果写回上下文
    A->>T: Step 2 调用 python_calculator 精确计算净利率/差值
    T-->>A: 返回精确数值
    A-->>S: Step 3 综合证据收敛输出
    S-->>U: event: token (流式) + event: done (页码来源/Trace/Token)
```

---

## 实测数据规模与无泄露评测报告

完整实验原始输出见 [eval_reports/m4_eval_report.md](eval_reports/m4_eval_report.md)。

### 1. 实测语料规模
- **已入库文档**：**30 份**真实多期 A 股财报 PDF（20 家跨行业 2026Q3 三季报 + 10 家 140~389 页完整 2025A 年报，合计超 3,000 页）
- **总分块数**：**13,346**（`child: 8,746` / `parent: 3,697` / `table: 903`），Qdrant 可检索向量池 **`9,601`** 点
- **多期财务表**：零手工 `OVERRIDE` 自动落库 **`29`** 条 `(stock_code, period)` 记录

### 2. 检索层四模式消融实验（24 题 × 4 模式，代码硬算）

**全库无过滤（在 ~9,601 向量真实池中直接召回，Top-5）**

| 检索模式 | 题数 | Hit@5 | MRR@5 | 平均检索耗时 (ms) |
|---|---:|---:|---:|---:|
| `bm25`（纯稀疏 BM25） | 24 | 66.67% | 0.6181 | 28.4 |
| `dense`（纯向量 Qdrant BGE-M3） | 24 | 87.50% | 0.6944 | 958.9 |
| `hybrid`（Dense + BM25 + RRF） | 24 | **95.83%** | 0.7097 | 59.3 *(含 LRU 缓存)* |
| `hybrid_rerank`（Hybrid + BGE-Reranker） | 24 | **95.83%** | **0.9375** | 1410.8 |

**带 Metadata 过滤（按公司 + 报告期预过滤，Top-5）**

| 检索模式 | 题数 | Hit@5 | MRR@5 | 平均检索耗时 (ms) |
|---|---:|---:|---:|---:|
| `bm25` | 24 | 83.33% | 0.7188 | 45.0 |
| `dense` | 24 | 91.67% | 0.7986 | 227.0 |
| `hybrid` | 24 | **95.83%** | 0.7951 | 268.3 |
| `hybrid_rerank` | 24 | **95.83%** | **0.9583** | 2011.8 |

**核心实验结论**：
1. **在近万块完整年报+三季报混合池中，RRF 混合检索显著优于单路检索**：全库无过滤下 Hit@5 从纯 BM25 的 `66.67%`、纯 Dense 的 `87.50%` 提升至 **`95.83%`**。
2. **大规模长文本库下 Reranker 带来大幅排序收益（与小规模纯表格库结论截然不同）**：`hybrid_rerank` 在保持 `95.83%` Hit@5 的同时，将全库无过滤 MRR@5 从 `0.7097` 提升至 **`0.9375` (+0.228)**，带过滤场景达到 **`0.9583`**；代价是平均耗时增加约 `1.3~1.7s`。因此系统支持前端动态切换：日常快查用 `hybrid`，高精度深度研报检索可切 `hybrid_rerank`。

### 3. 端到端独立盲测集（`eval_data/blind_test_set.json`，严格线上同链路）
- **评测纪律**：严格调用线上同一 `AgentEngine`，无评测专属 Prompt、无 Few-shot 泄题，代码客观校验实体、数值（±1.5% 容差）、工具调用合规性与无答案拒答。
- **总通过率**：**16 / 16 (100.0%)** | 平均端到端耗时：**3.60 s**
- 覆盖 8 类场景：`fact_q3 (2/2)`、`fact_annual (2/2)`、`multi_period (2/2)`、`sql_aggregate (3/3)`、`composite 跨工具复合 (2/2)`、`annual_text (1/1)`、`multi_turn 多轮指代消解 (2/2)`、`no_answer 无答案拒答 (2/2)`。

---

## 目录结构

```text
AlphaLens/
├── src/
│   ├── cli.py                       # 统一 CLI：ingest / refresh-metrics / fetch / stats / search / ask / chat / serve / eval
│   ├── core/                        # 【100% 领域无关通用底座】
│   │   ├── config.py                # pydantic-settings 配置中心
│   │   ├── llm/client.py            # AsyncOpenAI 封装（chat / stream / structured_output / 分级重试）
│   │   ├── embeddings/              # BaseEmbedder 抽象 + APIEmbedder(并发) + LocalBGEEmbedder(CUDA fp16)
│   │   ├── storage/sqlite_store.py  # SQLite（documents / chunks / sessions / messages / traces）
│   │   ├── ingestion/               # 分层 PDF 表格保真解析(子进程防崩) + Parent-Child 切块 + SHA-256 增量管道
│   │   ├── retrieval/               # QdrantVectorStore + BM25Index + APIReranker + HybridRetriever(RRF+LRU)
│   │   └── agent/                   # ToolRegistry + ConversationMemory(改写/摘要) + AgentEngine 多步循环
│   ├── domains/
│   │   ├── base.py                  # DomainPlugin 插件抽象契约
│   │   └── finance/                 # 金融领域插件（词典 / 动态元数据 / 多期指标抽取 / 巨潮抓取 / SQL与AST计算器）
│   ├── api/                         # FastAPI 异步 SSE 后端与依赖容器
│   └── eval/                        # 无泄露检索消融与端到端盲测评测框架
├── web/                             # 原生轻量单页前端（HTML + CSS + ES6 POST-SSE）
├── eval_data/                       # 检索消融集、Dev 集与独立 Blind Test 集
├── eval_reports/                    # 离线消融与盲测实验报告
├── tests/                           # 24 项 pytest 单元测试与 API 集成测试
├── Dockerfile & docker-compose.yml  # 一键容器化部署
└── pyproject.toml / requirements.txt
```

---

## 快速开始

### 1. 本地安装与配置

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY 与 SILICONFLOW_API_KEY
```

> **切换本地 GPU Embedding（可选）**：若需私有化离线大批量入库，安装 `pip install -e ".[local]"`，并在 `.env` 设置 `EMBEDDING_PROVIDER=local` 即可自动调用本地 CUDA GPU (`fp16`) 运行 `BAAI/bge-m3`。

### 2. 抓取 / 增量入库与启动服务

```bash
# （可选）通过巨潮接口批量下载任意 A 股多期财报 PDF
python -m src.cli fetch --codes 600519,000858,002594 --years 2025,2026 --types A,Q3 --output data/pdfs

# 增量入库（支持单 PDF 或目录，重复文件自动 SHA-256 毫秒跳过）
python -m src.cli ingest data/pdfs --domain finance

# 启动 FastAPI 异步后端与原生单页前端
python -m src.cli serve --host 127.0.0.1 --port 8000
# 浏览器访问 http://127.0.0.1:8000 （API 文档：http://127.0.0.1:8000/docs）
```

### 3. CLI 问答、评测与单元测试

```bash
# 多步 Agent 命令行提问与交互多轮对话
python -m src.cli ask "2026Q3归母净利润为亏损的是哪家？用计算器算净利率并查茅台2025年报风险"
python -m src.cli chat --domain finance

# 运行全量单元测试（24 项）
pytest tests/ -v

# 复现四模式检索消融与端到端盲测
python -m src.cli eval --retrieval-file eval_data/retrieval_ablation.json --agent-file eval_data/blind_test_set.json
```

### 4. Docker 一键部署

```bash
docker compose up --build -d
```

---

## 已知局限与后续演进

1. **繁体港交所公告单/累计列识别**：在坚持零手工 `OVERRIDE` 前提下，极少数繁体港交所格式三季报（如工商银行）的纯自动抽取可能将单季列与累计列混淆；后续可引入繁体财务表头专门映射与跨表勾稽校验（如利润表与指标表交叉核对）。
2. **超大年报尾部附注表格**：为平衡解析吞吐（300 页年报 < 30 秒），第 46 页后的审计附注采用全量高速文本入库而非逐页矢量边框抽表，若需对第 200 页附注做精确单元格级提取，可按需调大 `max_table_pages` 或接入异步队列离线精解析。
3. **分布式扩展演进**：当前单机版采用 Qdrant 本地持久化 + SQLite WAL，面向全市场 5,000 家 A 股（百万级 chunk）演进时，仅需将 `QdrantVectorStore` 指向独立 Qdrant Server 集群、将 BM25 替换为 Elasticsearch / Qdrant Sparse Vectors、并将 SQLite 迁至 PostgreSQL + Celery 异步解析队列即可平滑扩展。
