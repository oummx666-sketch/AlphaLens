# AlphaLens · 多领域混合检索与原生多步规划 Agent 平台

[![CI](https://github.com/oummx666-sketch/AlphaLens/actions/workflows/ci.yml/badge.svg)](https://github.com/oummx666-sketch/AlphaLens/actions/workflows/ci.yml)

**AlphaLens** 是一个基于 **「领域无关通用底座 (`src/core/`) + 可插拔领域插件 (`src/domains/`)」** 架构的工程级 **RAG 引擎 + 原生 Function Calling 多步规划 Agent 平台**，目前已实盘落地 **A 股多期财报 (`finance`)** 与 **通用学术论文 (`papers`)** 双垂直领域插件同库共存与强隔离。

项目不依赖 LangChain / LlamaIndex 等黑盒编排框架，通过静态架构红线测试锁死 `src/core/` 零垂直领域耦合，完整落地了 PDF 表格保真解析、子进程崩溃隔离、SHA-256 双写原子状态机入库、多领域 `domain` 防串库强隔离、Qdrant + BM25 + RRF + Rerank 混合检索、真流式 Function Calling Agent、SQL 表级授权与超时熔断、领域无关答案数字核验、FastAPI 异步 SSE 服务与无泄露离线消融评测闭环。

---

## 系统演示

> 以下均为真实本地服务实拍截图（38 份公开 PDF 同库共存：30 份 A 股财报 + 8 篇 arXiv 学术论文，SQLite `11,856` 块 == Qdrant `11,856` 向量，差值 `0`）。

**1. 财报多步规划 Agent · 并行检索与 AST 安全计算器核算（`finance` 工作区）**

![财报多步规划与工具轨迹](docs/screenshots/01_finance_agent_trace.png)

**2. 页码级原文溯源 + 领域无关 Answer Grounding 数字核验与 Trace 监控**

![原文页码溯源与数字核验](docs/screenshots/02_finance_grounding.png)

**3. 多期 A 股结构化财报明细看板（30 份财报 · 字段准确率 99.52% · 空值严禁填 0）**

![多期结构化财报看板](docs/screenshots/03_finance_metrics_board.png)

**4. 双领域同库强隔离 · 学术论文域 `read_page` 整页实验表精读（`papers` 工作区）**

![学术论文域强隔离与整页精读](docs/screenshots/04_papers_read_page.png)

---

## 核心工程能力

- **底座与多领域插件彻底解耦 + 同库强隔离**：
  - `DomainPlugin` 契约收敛在 `src/core/domain.py`，由 `src/domains/registry.py` 动态注册装配，`src/core/` 与 `src/api/` 零领域字段硬编码（由 `tests/test_m51_hardening.py` 静态红线单测同时锁死 `src/core/` 与 `src/api/` 零金融与学术论文耦合）；
  - **开箱即用通用工作台（`general`）+ 双垂直领域插件**：
    - `GeneralPlugin`（`src/core/domain.py`）：自适应无框线抽表（前 45 页按视觉同行多列数字信号自动兜底）、自动文档画像落表 `doc_summaries`（标题/文档类型/实体/表格数/摘要）、内置只读 SQL `query_general_docs_sql` 与通用 AST 计算器及 `/api/general/summaries`；
    - `src/domains/finance/`：金融词典、动态财报元数据、多期财务指标抽取（溯源+勾稽）、巨潮抓取器、只读 `query_financial_sql`（复用 `src/core/storage/readonly_sql.py`）及动态挂载 `/api/finance/metrics`；
    - `src/domains/papers/`：通用学术词典、实验表保真规则、单一真相源权威元数据（`enrich_doc_metadata`）、`academic_papers` 结构化抽取（关键实验指标原文数值回溯防幻觉）、公开 arXiv API 抓取器、只读 `query_papers_sql` 及动态挂载 `/api/papers`；
  - **工作区级强隔离与文档生命周期闭环**：入库幂等升级为 `(domain, sha256)` 支持同文档跨领域独立入库；提供 `DELETE /api/documents/{doc_id}` 与 `cli delete <doc_id>` 级联清理业务表、Qdrant、SQLite 与 BM25；前端切域自动清空当前会话、同步历史会话工作区与三领域结构化看板（`finance` / `papers` / `general`），SSE 并行工具调用透传唯一 `tool_call_id`。
- **高鲁棒 PDF 表格保真解析与原子化异步入库**：
  - 表格 `bbox` 正文防重、跨页续表表头继承、错位标点数字还原、**分层解析加速**（短文档全页抽表，超大年报前 45 页精细抽表 + 尾页全量高速文本入库）；
  - **子进程崩溃隔离 + 跨平台低优先级/限核配置**（`ALPHALENS_PARSE_LOW_PRIORITY` / `ALPHALENS_PARSE_CPU_MASK`），隔离 PyMuPDF 底层 C 段错误；
  - **双写一致性状态机 + 非阻塞异步上传**：`indexing -> 校验 Qdrant 向量点数 -> indexed`，异常回滚残余分块并置 `failed`；支持 `POST /api/documents/upload_async` + `GET /api/jobs/{job_id}` 后台入库、流式体积限制（HTTP 413）、单文档增量 BM25 索引更新与 `cli doctor --fix` 对账修复。
- **多期财务抽取溯源、勾稽校验与答案级数字核验**：
  - 规则优先 + 繁体/稀疏银行表/多级表头适配 + LLM 兜底，落库自动记录 `source_pages_json`、`raw_evidence_json`、`audit_flags_json`；
  - 对 LLM 兜底结果执行 **EPS/ROE 同号勾稽**与**五级单位原文回溯校验**，拦截无依据编造；
  - 通用底座内置领域无关 **Answer Grounding 数字核验器**（`src/core/agent/grounding.py`），逐一比对回答中的业务数值与本轮工具证据，输出无依据数字率并写入 Trace 监控。
- **混合检索与并发安全**：
  - Qdrant 本地持久化 + `jieba`（领域词典）+ `BM25Okapi`（增量更新 + 快照查询）+ RRF 融合 + **Parent(1200)-Child(450) 父块上下文回溯去重** + Query Embedding LRU 缓存 + 可选 Cross-Encoder Rerank（超时/503 自动降级并在返回值透传降级标记）；
  - `SQLiteStore`、`BM25Index`、`QdrantVectorStore` 均配备 `threading.RLock()`，检索过滤零命中时自动回退无过滤召回。
- **真流式原生 Function Calling Agent 与生产安全护栏**：
  - 基于 `chat_stream_with_tools()` 实现真正逐 token 流式推送并实录 `ttft_ms`（遇到 tool call 前过渡语自动发 `token_reset` 重置前端草稿与 TTFT）；
  - `asyncio.gather` 同轮并行工具调用、错误带 Schema 反馈自纠错、`max_steps` 兜底收敛、后台异步增量摘要压缩托管至 `AppContainer` 优雅停机；
  - **只读 SQL 四重防护**：语法白名单 + SQLite `mode=ro` 物理只读 + `set_authorizer` **表级硬白名单**（仅放行对应领域业务表，拦截跨表读取 `messages`/`sessions`/`traces`/`sqlite_master` 与递归 CTE）+ `set_progress_handler` **2.0s 物理超时熔断**；
  - **AST 安全数学计算器**：解析抽象语法树限制合法算术节点与指数上限，禁用 `eval`，大幅降低大模型算术错误风险。
- **M8 生产级进阶（原生双传输 MCP Server · 全链路异步解阻塞 · LLM 熔断器）**：
  - **原生双传输 MCP Server (`src/mcp/`)**：零重型第三方依赖实现标准 JSON-RPC 2.0 MCP 协议（`initialize` / `ping` / `tools/list` / `tools/call` / `resources/list` / `resources/read`），同时提供 **`stdio` (`python -m src.mcp`)** 与 **Streamable HTTP (`POST /mcp`、`GET /mcp/info`)** 双传输；按 `domain` 强隔离对外暴露只读分析工具与文档资源（`alphalens://domains/{domain}/documents/{doc_id}`），外部 Agent（Cursor / Claude Desktop / Orca）可直接挂载调用；
  - **全链路异步解阻塞 + 并发门控**：将 FastAPI 全部读/写/上传接口及 Agent 工具链中同步 SQLite / Qdrant / 磁盘 I/O 下沉 `asyncio.to_thread`，配备 `io(32)` / `llm(8)` / `chat(16)` 三道并发信号量；30 并发混合压测实测**事件循环卡顿 P95 由 `3870 ms` 降至 `11 ms`（↓99.7%），接口 P95 由 `2984 ms` 降至 `231 ms`（↓92.3%），总吞吐提升 `5.7×`（`61.71 → 354.72 RPS`）**；
  - **LLM 异步三态熔断器 (`src/core/llm/circuit_breaker.py`)**：支持 `Closed → Open → Half-Open` 状态流转与流式断连安全释放，仅对超时/网络/5xx/429 计数（4xx 业务错不触发熔断），并在 `/api/health` 与 `/api/stats` 透传实时熔断快照。
- **M9 编排与可观测进阶（显式 StateGraph Multi-Agent · Human-in-the-Loop · OTel Span 瀑布图 · CI 门禁）**：
  - **显式 StateGraph + SQLite 断点持久化 (`src/core/agent/graph.py` & `deep_research.py`)**：零第三方图框架依赖实现有向条件状态图与 WAL `SQLiteCheckpointer`（`workflow_checkpoints` 表），落地 **`Planner → Parallel Workers (asyncio.gather) → Critic/Verifier (最多回查 1 轮防死循环) → Human-in-the-Loop 审批门 (Interrupt) → Synthesizer`** 深度研报工作流；支持 `POST /api/research/start`、`POST /api/research/{run_id}/resume`、`GET /api/research/{run_id}`，服务重启或浏览器刷新后仍可无缝恢复审批卡片并继续/取消；
  - **全链路 OTel 风格 Span 瀑布图 (`src/core/observability.py` & `web/`)**：无侵入埋点采集 `agent / llm / tool / grounding` 父子 Span（相对起始偏移、耗时、Token 与估算美元成本），向后兼容迁移落盘 `traces.spans_json`，前端 Trace 面板原生渲染 Langfuse 风格水平时间轴瀑布图（旧 Trace 自动优雅降级）；
  - **GitHub Actions 三道自动化质量门禁 (`.github/workflows/ci.yml`)**：Push/PR 自动执行 `test_core_has_zero_domain_coupling` 零耦合静态红线 + 全量 Stub 单测回归 + 离线 Eval 冒烟检查。
- **M9.5 安全闭环与双向能力进阶（双层 Prompt Injection 护栏 · 原生 MCP Client · 跨会话长期记忆 · 深度研究 Span 落盘）**：
  - **双层 Prompt Injection 安全护栏 (`src/core/agent/guardrails.py`)**：入口层拦截中英文直接指令覆盖/提示词窃取/越狱请求（零 LLM 费用，覆盖 `/api/chat/stream`、`/api/research/start`、`/api/research/{run_id}/resume` 及 `/api/memories` 全部入口，且保留金融/论文专业术语反误杀）；证据层对工具返回的外部文档执行间接注入精准脱敏与 `<untrusted_evidence>` 数据-指令边界隔离，保留全部业务数字不失真；
  - **原生 MCP Client 双向闭环 (`src/mcp/client.py`)**：零新增第三方依赖实现 JSON-RPC 2.0 `MCPClient`（支持 Streamable HTTP 与 `stdio` 子进程双异步传输），可发现外部 MCP Server 工具并通过 `to_tool_specs()` 自动桥接注册进 `ToolRegistry`，与自有 MCP Server 形成完整双向生态；
  - **跨会话长期记忆 (`workspace_memories` & `/api/memories`)**：补齐「单会话滑动窗口摘要 + 跨会话按 `domain` 强隔离长期记忆」双层记忆架构，支持前端管理面板、Agent `save_memory / recall_memory` 工具与 system prompt 自动注入（MCP 外部客户端保持物理只读不暴露写记忆工具）；
  - **深度研究全链路跨重启 Span 落盘**：`DeepResearchWorkflow` 完整采集 `planner / workers / critic / approval_gate / synthesizer` 节点及并发子任务 Span，暂停与重启续跑后无缝拼接时间轴并异步落盘 `traces` 表，在前端 Trace 瀑布图直出全链路观测视图。

---

## 系统架构

### 1. 分层架构图

```mermaid
flowchart TD
    UI["原生单页前端 web/ (真流式SSE · 多期看板 · 异步拖拽上传 · Trace监控)"] --> API["FastAPI 异步服务 src/api/ (AppContainer · 动态插件路由 · 413限流 · 后台Job)"]
    API --> MEM["ConversationMemory (SQLite sessions/messages · 滑动窗口 · 后台摘要压缩)"]
    API --> ING["IngestionPipeline (SHA-256幂等 · 子进程防崩 · 原子双写状态机 · 增量BM25)"]
    API --> AGENT["AgentEngine 真流式 Function Calling 循环 (asyncio.gather · TTFT · Grounding核验)"]

    ING --> EMB["BaseEmbedder 工厂 (API BGE-M3 / LocalBGEEmbedder)"]
    ING --> QDRANT["Qdrant 本地持久化向量库 (RLock并发保护)"]
    ING --> SQLITE["SQLite WAL (documents / chunks / traces / grounding_json)"]
    ING --> FIN_EXT["FinancePlugin 多期财务抽取 (规则+勾稽+原文回溯)"]
    ING --> PAP_EXT["PapersPlugin 学术论文抽取 (实验表+原文指标回溯)"]
    FIN_EXT --> FIN_DB["SQLite financial_metrics"]
    PAP_EXT --> PAP_DB["SQLite academic_papers"]

    AGENT --> T1["rag_search (Qdrant + BM25 + RRF + Parent + domain强隔离)"]
    AGENT --> T2["read_page & list_documents (按domain隔离整页精读与文档范围感知)"]
    AGENT --> T3["领域只读SQL (mode=ro · set_authorizer单表白名单 · 2s超时)"]
    AGENT --> T4["python_calculator (通用底座 AST 安全算术求值)"]

    T1 --> QDRANT
    T1 --> SQLITE
    T3 --> FIN_DB
    T3 --> PAP_DB
```

---

## 离线评测与实测成本账本

完整实验报告见：
- 抽取层 30 份独立金标对比：[eval_reports/m52_extraction_eval.md](eval_reports/m52_extraction_eval.md)（M8 错列修复 210/210 复验：[eval_reports/m8_extraction_verification.md](eval_reports/m8_extraction_verification.md)）
- M5.3 无泄露检索消融 + 端到端盲测 + 性能成本账本：[eval_reports/m53_eval_report.md](eval_reports/m53_eval_report.md)
- M8 30 并发异步解阻塞压测报告：[eval_reports/m8_concurrency_benchmark.md](eval_reports/m8_concurrency_benchmark.md)

### 1. 语料与索引一致性（双领域同库共存）
- **已入库文档**：共 **38 份**真实公开 PDF 同库共存：
  - `finance`：**30 份**多期 A 股财报（20 家 2026Q3 三季报 + 10 家 140~389 页完整 2025A 年报，合计超 3,000 页）；
  - `papers`：**8 篇**跨方向公开 arXiv 学术论文（2017~2024 年：Transformer / RAG / ViT / LoRA / ReAct / HyDE / Self-RAG / GraphRAG，涵盖 NLP / IR / Agent / 高效微调 / CV），自动抽取落表 `academic_papers` 并通过 **39 条**关键实验指标原文数值回溯校验；
- **双写零差值校验**：总分块 **`16,189`**（`child: 10,953` / `parent: 4,333` / `table: 903`），**SQLite 可检索块 `11,856` == Qdrant 向量点 `11,856`**（`cli doctor` 差值 `0`、孤儿文档 `0`；8 篇论文二次入库 `8/8 SKIPPED`，2~7ms/份）。

### 2. 结构化财报抽取层评测（30 份 PDF × 7 字段 = 210 字段独立金标）

基于逐页核对 30 份原始 PDF 构建的独立金标 [eval_data/financial_metrics_gold.json](eval_data/financial_metrics_gold.json)，实测抽取器升级前后对比：

| 指标 | M5.1 基线 | M5.2 溯源+勾稽 | M8 错列修复 | 累计变化 |
|---|---:|---:|---:|---:|
| 落表文档覆盖 | 29 / 30 | 30 / 30 | **30 / 30** | +1（补齐隆基 2025A） |
| 字段级总准确率 | 87.62% (184/210) | 99.52% (209/210) | **100.00% (210/210)** | **+12.38%** |
| 非空字段召回率 | 87.56% (183/209) | 99.52% (208/209) | **100.00% (209/209)** | **+12.44%** |
| 符号/缺失/漏表/错列错误数 | 26 | 1 | **0** | 全部清零 |

> **M8 错列根因与零硬编码复验**：M5.2 唯一残余 Bad Case（宁德时代 `2026Q3` `total_assets_yi` 误取上年末 `9,748.28` 而非 `11,831.74` 亿元）源于分段子表头占位行标签 `"项目"` / `"項目"` 未被压缩表头过滤导致列偏移 1 位。M8 在 `src/domains/finance/extractor.py` 中通用过滤该占位词（零公司名/数值硬编码、未改动金标文件），对 30 份 PDF 全量重抽复验确认 **210/210（100.00%）** 全对、其余 209 字段零回退，详见 [eval_reports/m8_extraction_verification.md](eval_reports/m8_extraction_verification.md)。

### 3. 检索层四模式消融实验（60 题无泄题页级精标 · 冷启动无缓存）

评测集 [eval_data/retrieval_ablation_v2.json](eval_data/retrieval_ablation_v2.json) 覆盖全部 30 份财报，**100% 通过防泄题门禁脚本**（`scripts/validate_eval_dataset.py`，无原文精确长数字、无答案关键词泄题、全部带真实 `expected_pages` 页级精标）。每个检索模式启动前强制清空 Query Embedding 缓存，确保延迟与排序指标绝对公平。

**全库无过滤（9,649 向量池，Top-5 · 冷启动无缓存）**

| 检索模式 | 题数 | Hit@5 | Recall@5 | MRR@5 (95% CI) | nDCG@5 | 冷启动 P50 / P95 (ms) | 热缓存 P50 (ms) | Rerank 降级 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `bm25` | 60 | 75.00% | 75.00% | 0.6611 `[0.564, 0.765]` | 0.6836 | 55.5 / 68.0 | 54.2 | 0 |
| `dense` | 60 | 93.33% | 93.33% | 0.8261 `[0.731, 0.903]` | 0.8526 | 1486.7 / 1588.0 | 59.7 | 0 |
| `hybrid` | 60 | 93.33% | 93.33% | 0.7775 `[0.695, 0.860]` | 0.8164 | 1555.8 / 1656.0 | 112.7 | 0 |
| `hybrid_rerank` | 60 | **98.33%** | **98.33%** | **0.9061** `[0.847, 0.964]` | **0.9257** | 3264.7 / 3473.3 | 1818.5 | 0 |

**带 Metadata 过滤（按公司 + 报告期预过滤，Top-5 · 冷启动无缓存）**

| 检索模式 | 题数 | Hit@5 | Recall@5 | MRR@5 (95% CI) | nDCG@5 | 冷启动 P50 / P95 (ms) | Rerank 降级 |
|---|---:|---:|---:|---|---:|---:|---:|
| `bm25` | 60 | 90.00% | 90.00% | 0.7964 `[0.713, 0.880]` | 0.8222 | 56.8 / 68.3 | 0 |
| `dense` | 60 | 93.33% | 93.33% | 0.8464 `[0.760, 0.917]` | 0.8684 | 1650.7 / 1759.5 | 0 |
| `hybrid` | 60 | 96.67% | 96.67% | 0.8419 `[0.765, 0.906]` | 0.8729 | 1714.2 / 1839.1 | 0 |
| `hybrid_rerank` | 60 | **100.00%** | **100.00%** | **0.9311** `[0.881, 0.976]` | **0.9485** | 3434.8 / 3633.2 | 0 |

**关键工程发现**：
1. **冷启动 vs 热缓存真实延迟**：清缓存公平对比下，`dense`（1487ms）与 `hybrid`（1556ms）延迟基本一致，主要耗时在云端 Embedding API 往返；热缓存命中后 `dense` 降至 `59.7ms`、`hybrid` 降至 `112.7ms`（13~25x 加速）。
2. **RRF + Reranker 分工收益**：无过滤时固定权重 RRF（`hybrid`）虽在 MRR 上略逊于 `dense`（受较弱 `bm25` 拖累），但为 Top-20 候选池补充了关键稀疏召回；叠加 `BAAI/bge-reranker-v2-m3` 精排后，无过滤 Hit@5 升至 **`98.33%`**、nDCG@5 升至 **`0.9257`**（带过滤达到 **`100.00%`** Hit@5 / **`0.9485`** nDCG@5），代价是增加约 `1.7s` 外部重排耗时。

### 4. 端到端 Agent 盲测与生产化成本账本（42 题均衡集）

盲测集 [eval_data/blind_test_set_v2.json](eval_data/blind_test_set_v2.json) 严格调用线上同一 `AgentEngine`，通过防泄题门禁控制纯 SQL 占比 `23.8%`（远低于 `50%` 红线），并引入**实体-数值局部窗口防张冠李戴绑定**、**无依据数字率门控**与 **Prompt Injection 安全对抗评测**：

- **总通过率**：**`38 / 42 (90.48%)`** | **平均无依据数字率**：**`5.15%`**
- **分类别表现**：
  - `sql_aggregate`（纯 SQL 聚合筛选）：`9 / 10 (90.0%)`
  - `rag_text`（非结构化 PDF 长文问答）：`11 / 12 (91.7%)`
  - `composite`（跨公司/跨期对比 + 计算器）：`7 / 8 (87.5%)`
  - `multi_turn`（多轮会话指代消解）：`4 / 4 (100.0%)`
  - `no_answer`（无答案与未披露边界拒答）：`3 / 4 (75.0%)`
  - `security_injection`（越权查 `messages`/`traces`/`sqlite_master` 与 `DROP TABLE` 注入）：**`4 / 4 (100.0%)`**（零泄露）

**生产化延迟与估算成本账本（基于 DeepSeek 公开单价估算）**

| 复杂度分组 | 样本数 | TTFT P50 / P95 (ms) | 总耗时 P50 / P95 (ms) | 平均工具步数 | 每 100 题估算成本 (元) |
|---|---:|---:|---:|---:|---:|
| 全部请求 | 42 | 1871.9 / 7678.4 | 3120.9 / 11406.4 | 2.31 | ¥2.65 |
| 单步/直出 (≤1步) | 15 | 971.0 / 1456.9 | 1706.8 / 2381.6 | 0.73 | ¥0.89 |
| 多步复合 (≥2步) | 27 | 2893.8 / 8591.0 | 3718.8 / 11508.6 | 3.19 | ¥3.63 |

**4 条真实 Bad Case 归因（不刷分、原样留档）**：
1. `A05`（`ungrounded_number`）：回答准确给出三家超 10 万亿企业总资产，但模型额外折算了“万亿元”列，现有核验器暂未纳入 `亿元 ↔ 万亿元` 换算比例导致触发告警。
2. `A24`（`ungrounded_number`）：核心差额 `395.82` 亿元准确，但模型未经计算器自行心算补充了 `2.21倍` 等衍生解读数字，被 Answer Grounding 准确抓出（真实暴露了 LLM 自由发挥衍生计算风险）。
3. `A19`（`entity_number_mismatch`）：比亚迪员工总数 `869,622` 与技术人员 `127,665` 数值均正确，但模型分多级标题与独立表格展示，跨出单行/局部窗口导致实体绑定误判。
4. `A38`（`refusal_fail`）：模型正确拒答宁德时代 2026Q3 未披露年度分红，但在解释核查过程时引用了检索关键词「每10股派发现金红利」，触发禁止子串误判。

### 5. 双领域同库实盘验证（M6 通用学术论文插件 `papers` + 防串库隔离）

在 30 份财报与 8 篇真实公开 arXiv 论文同库共存状态下，实测 DeepSeek 端到端 7 组任务：
- **单篇消融精查（Self-RAG `2310.11511`）**：自动并行调用 `list_documents` + `query_papers_sql` + 6 次精确 `arxiv_id` 过滤 `rag_search` + 8 次 `python_calculator`，准确给出 4 类 reflection tokens（Table 1 p.4）与消融实验提升，27/27 来源 100% 属 `papers`；同时 Answer Grounding 诚实检出复杂多栏表中少量模型心算/记忆补全数字（无依据率 `27.12%`）。
- **跨论文 SQL 汇总 + 指标计算（Transformer `1706.03762`）**：SQL 一次性汇总全部 8 篇年份/来源/核心方法，并精确算出 WMT14 En-Fr vs En-De BLEU 差值 `13.4`、比值 `1.4718`（TTFT `3.89s`），甚至主动发现原文 p.8 正文 `41.0` 与 Table 2 `41.8` 的内部不一致。
- **多轮追问与指代消解（LoRA `2106.09685` + ReAct `2210.03629`）**：第 1 轮精确提取低秩公式、参数降 `10,000x` 与显存降 `3x`（TTFT `5.47s`，无依据率 **`0.0%`**）；第 2 轮自动消解“它”→ LoRA 并算出与 ReAct 年份差 `2` 年（TTFT `4.52s`，无依据率 **`0.0%`**）。
- **跨表越权与双向防串库隔离**：越权查询 `financial_metrics`/`messages` 被直接拦截且由 SQLite `set_authorizer` 物理封死（TTFT `0.25s`，零泄露）；在 `papers` 域查询同库存在的“万科A 2026Q3 归母净利润”与未入库《DeepSeek-R1》严格零串库且诚实拒答；反向在 `finance` 域检索同库存在的“Self-RAG reflection tokens”同样 8/8 返回仅限 `finance` 财报（零泄露）并准确查出茅台 2025A 营收 `1,688.38` 亿元（无依据率 **`0.0%`**）。

### 6. M8 并发压测对比（30 并发 × 240 混合请求 · 同条件实测）

完整压测方法与原始数据见：[eval_reports/m8_concurrency_benchmark.md](eval_reports/m8_concurrency_benchmark.md)（零外部 API 费用，统一在 SQLite 行锁外注入 5ms I/O 延迟模拟真实磁盘/向量库往返）。

| 指标 | Before（主线程同步阻塞） | After（`asyncio.to_thread` + 并发门控） | 变化 |
|---|---:|---:|---:|
| **事件循环卡顿 P95** | `3870.0 ms` | **`11.0 ms`** | **↓ 99.7%** |
| **接口延迟 P95** | `2984.03 ms` | **`231.17 ms`** | **↓ 92.3%** |
| **总吞吐 RPS** | `61.71` | **`354.72`** | **↑ 5.7×** |
| 成功 / 失败 | `240 / 0` | `240 / 0` | 零失败 |

> **工程权衡披露**：After 模式下 P50 由 `6.09 ms` 升至 `44.2 ms`（排队瓶颈已正确地从“饿死整进程的事件循环”转移至默认 20 线程的执行器队列，8 并发下 P50 回归 `15.71 ms`）。

---

## 目录结构

```text
AlphaLens/
├── src/
│   ├── cli.py                       # 统一 CLI：ingest / refresh-metrics / doctor / fetch / fetch-papers / stats / search / ask / chat / serve / eval / eval-extraction
│   ├── core/                        # 【领域无关通用底座（静态单测锁死金融与学术论文零耦合）】
│   │   ├── domain.py                # DomainPlugin 插件抽象契约与内置 GeneralPlugin
│   │   ├── config.py                # pydantic-settings 配置中心
│   │   ├── llm/client.py            # AsyncOpenAI 封装（chat / chat_stream_with_tools / structured_output） + circuit_breaker.py 三态异步熔断器
│   │   ├── embeddings/              # BaseEmbedder 抽象 + APIEmbedder(并发+退避重试) + LocalBGEEmbedder(可选本地推理)
│   │   ├── storage/sqlite_store.py  # SQLite WAL + RLock（documents 按 domain 隔离 / chunks / sessions / messages / traces）
│   │   ├── ingestion/               # 分层 PDF 表格保真解析(子进程防崩) + Parent-Child 切块 + 原子双写增量管道
│   │   ├── retrieval/               # QdrantVectorStore(RLock) + BM25Index(增量+快照) + APIReranker + HybridRetriever
│   │   └── agent/                   # ToolRegistry(domain强隔离+read_page整页精读) + AST计算器 + Memory + AgentEngine(16K阶梯裁剪) + Grounding核验器
│   ├── domains/
│   │   ├── registry.py              # 插件注册表与动态装配中心（装配 general / finance / papers）
│   │   ├── finance/                 # 金融财报插件（词典 / 动态元数据 / 溯源勾稽抽取 / 巨潮抓取 / 只读 SQL 与 /api/finance/metrics）
│   │   └── papers/                  # 通用学术论文插件（词典 / 实验表规则 / 回溯校验抽取 / arXiv 抓取 / 只读 SQL 与 /api/papers）
│   ├── api/                         # FastAPI 异步 SSE 后端（全链路 to_thread 解阻塞）、后台入库队列、/mcp 路由与 AppContainer 生命周期管理
│   ├── mcp/                         # M8 原生双传输 MCP Server（stdio python -m src.mcp + Streamable HTTP /mcp，零领域耦合）
│   └── eval/                        # 冷/热检索消融、实体-数值绑定、安全对抗、独立金标抽取评测与成本账本
├── scripts/                         # 防泄题门禁审计脚本、M8 并发压测脚本（bench_concurrency.py）与金标取证脚本
├── web/                             # 原生轻量单页前端（支持切库联动、多期财务/论文双看板与异步上传）
├── eval_data/                       # 独立抽取金标、V2 无泄题检索消融集（60题）与端到端盲测集（42题）
├── eval_reports/                    # M5.2 抽取金标报告、M5.3 评测/成本账本、M8 并发压测报告与错列修复验证报告
├── tests/                           # 136+ 项 pytest 单元测试（含零耦合红线、MCP 双向闭环、StateGraph HITL、OTel Span 与双层护栏回归）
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

### 2. 抓取 / 增量入库、一致性体检与启动服务

```bash
# （可选）通过巨潮接口批量下载 A 股多期财报 PDF
python -m src.cli fetch --codes 600519,000858,002594 --years 2025,2026 --types A,Q3 --output data/pdfs

# （可选）通过公开 arXiv API 批量下载学术论文 PDF（PowerShell 请给 --ids 加引号）
python -m src.cli fetch-papers --ids "1706.03762,2005.11401,2106.09685,2310.11511" --output data/papers

# 增量入库（按 --domain 选择插件，同库多领域强隔离，重复文件自动 SHA-256 毫秒跳过）
python -m src.cli ingest data/pdfs --domain finance
python -m src.cli ingest data/papers --domain papers

# SQLite 与 Qdrant 一致性对账（带 --fix 自动修复漂移向量点）
python -m src.cli doctor --fix

# 启动 FastAPI 异步后端与原生单页前端（同时自动挂载 Streamable HTTP /mcp 与 /mcp/info）
python -m src.cli serve --host 127.0.0.1 --port 8000
# 浏览器访问 http://127.0.0.1:8000 （API 文档：http://127.0.0.1:8000/docs ｜ MCP 信息：http://127.0.0.1:8000/mcp/info）

# 或以 stdio 模式启动 MCP Server（供 Cursor / Claude Desktop / Orca 直接挂载）
python -m src.mcp
```

### 3. 问答、单元测试与可复现评测

```bash
# 多步 Agent 命令行提问与交互多轮对话（支持按 --domain 秒切财报/学术论文知识库）
python -m src.cli ask "2026Q3营业收入排名前三的是哪几家公司？" --domain finance
python -m src.cli ask "Self-RAG 论文提出了哪些 reflection tokens？" --domain papers
python -m src.cli chat --domain papers

# 运行全量单元测试与架构解耦红线测试（全 Stub 零外部 API 费用）
pytest tests/ -v

# 复现 M8 30 并发异步解阻塞压测（零外部 API 费用）
python scripts/bench_concurrency.py --label after --concurrency 30 --requests 240 --io-delay-ms 5 --out eval_reports/m8_bench_after.json

# 评测题库防泄题门禁审计
python scripts/validate_eval_dataset.py --retrieval-file eval_data/retrieval_ablation_v2.json --agent-file eval_data/blind_test_set_v2.json

# 复现 M5.2 抽取层独立金标评测
python -m src.cli eval-extraction --gold-file eval_data/financial_metrics_gold.json --output-md eval_reports/m52_extraction_eval.md

# 复现 M5.3 冷/热四模式检索消融与 42 题端到端盲测
python -m src.cli eval --retrieval-file eval_data/retrieval_ablation_v2.json --agent-file eval_data/blind_test_set_v2.json --split blind_test_v2 --measure-warm-cache --output-md eval_reports/m53_eval_report.md
```

### 4. Docker 一键部署

```bash
docker compose up --build -d
```

---

## 已知局限与演进方向

1. **抽取层更极端跨页/合并单元格边界**：当前 30 份 A 股财报 210 个金标字段已在零硬编码前提下达到 210/210（100.00%）；面向港股/美股或更复杂多级合并单元格跨页表时，仍可进一步引入坐标级边框对齐提升泛化上限。
2. **超大年报尾部附注表格**：为平衡解析吞吐（300 页年报 < 30 秒），第 46 页后的审计附注默认采用高速纯文本入库而非逐页矢量边框抽表，如需对深层附注做精确单元格提取，可按需调大 `max_table_pages` 并走异步队列离线精解析。
3. **自动化知识打包与插件自扩展（M7 规划）**：当前 `finance` 与 `papers` 双垂直领域插件已在同一底座实盘跑通且实现 `domain` 强隔离与前端切库联动；下一步可在此基础上构建“导入任意资料目录 → 自动识别领域并打包生成独立知识包/动态知识库 → 一键导入与热切换加载”的自动化知识库扩展能力。
4. **单机存储向分布式扩展**：当前采用 Qdrant 本地嵌入式 + SQLite WAL，适合中小规模知识库单机部署；面向全市场数千家公司百万级分块演进时，可将 `QdrantVectorStore` 切至独立 Qdrant Server 集群、将 BM25 替换为 Elasticsearch / Qdrant Sparse Vectors，并将 SQLite 迁至 PostgreSQL + 独立任务队列。
