# AlphaLens · 多期财报混合检索与多步投研 Agent 平台

**AlphaLens** 是一个面向 A 股多期上市公司定期报告（年报 / 季报）的工程级 **RAG 引擎 + 原生 Function Calling 多步规划 Agent 平台**。

项目不依赖 LangChain / LlamaIndex 等黑盒编排框架，采用 **「领域无关通用底座 (`src/core/`) + 可插拔领域插件 (`src/domains/`)」** 架构（通过 AST/静态单测锁死 `src/core/` 零金融耦合），完整落地了 PDF 表格保真解析、子进程崩溃隔离、SHA-256 双写原子状态机入库、Qdrant + BM25 + RRF + Rerank 混合检索、真流式 Function Calling Agent、SQL 表级授权与超时熔断、领域无关答案数字核验、FastAPI 异步 SSE 服务与无泄露离线消融评测闭环。

---

## 核心工程能力

- **底座与领域插件彻底解耦**：
  - `DomainPlugin` 契约收敛在 `src/core/domain.py`，由 `src/domains/registry.py` 动态注册装配，`src/core/` 与 `src/api/` 零金融字段硬编码（由 `tests/test_m51_hardening.py` 静态红线单测与第二插件热挂载测试保障）；
  - 金融分词词典、动态财报元数据识别、多期财务指标抽取、安全只读 SQL 与 AST 计算器及 `/api/finance/metrics` 路由全部收敛在 `src/domains/finance/`。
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
  - **只读 SQL 四重防护**：语法白名单 + SQLite `mode=ro` 物理只读 + `set_authorizer` **表级硬白名单**（仅放行 `financial_metrics`，拦截跨表读取 `messages`/`sessions`/`traces`/`sqlite_master` 与递归 CTE）+ `set_progress_handler` **2.0s 物理超时熔断**；
  - **AST 安全数学计算器**：解析抽象语法树限制合法算术节点与指数上限，禁用 `eval`，大幅降低大模型算术错误风险。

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
    ING --> FIN_EXT["FinancePlugin 多期财务抽取 (规则+勾稽+原文回溯+溯源页码)"]
    FIN_EXT --> FIN_DB["SQLite financial_metrics (stock_code, period)"]

    AGENT --> T1["rag_search (Qdrant + BM25 + RRF + Parent回溯 + 降级透明Rerank)"]
    AGENT --> T2["list_documents (动态感知库内文档范围)"]
    AGENT --> T3["query_financial_sql (mode=ro · set_authorizer白名单 · 2s超时熔断)"]
    AGENT --> T4["python_calculator (AST 安全算术求值)"]

    T1 --> QDRANT
    T1 --> SQLITE
    T3 --> FIN_DB
```

---

## 离线评测与实测成本账本

完整实验报告见：
- 抽取层 30 份独立金标对比：[eval_reports/m52_extraction_eval.md](eval_reports/m52_extraction_eval.md)
- M5.3 无泄露检索消融 + 端到端盲测 + 性能成本账本：[eval_reports/m53_eval_report.md](eval_reports/m53_eval_report.md)

### 1. 语料与索引一致性
- **已入库文档**：**30 份**真实多期 A 股财报 PDF（20 家跨行业 2026Q3 三季报 + 10 家 140~389 页完整 2025A 年报，合计超 3,000 页）
- **双写零差值校验**：总分块 **`13,346`**（`child: 8,746` / `parent: 3,697` / `table: 903`），**SQLite 可检索块 `9,649` == Qdrant 向量点 `9,649`**（`cli doctor` 零偏差）

### 2. 结构化财报抽取层评测（30 份 PDF × 7 字段 = 210 字段独立金标）

基于逐页核对 30 份原始 PDF 构建的独立金标 [eval_data/financial_metrics_gold.json](eval_data/financial_metrics_gold.json)，实测抽取器升级前后对比：

| 指标 | 优化前（M5.1 基线） | 优化后（M5.2 溯源+勾稽） | 变化 |
|---|---:|---:|---:|
| 落表文档覆盖 | 29 / 30 | **30 / 30** | +1（补齐隆基 2025A） |
| 字段级总准确率 | 87.62% (184/210) | **99.52% (209/210)** | **+11.90%** |
| 非空字段召回率 | 87.56% (183/209) | **99.52% (208/209)** | **+11.96%** |
| 符号/缺失/漏表错误数 | 16 | **0** | 全部清零 |

> **诚实披露残余 Bad Case（1/210）**：宁德时代 `2026Q3` `total_assets_yi` 金标为 `11,831.74` 亿元，当前抽取为 `9,748.28` 亿元（该表格“本报告期末”与“上年度末”错列导致误取上年末值），已在报告中明文留档。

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

---

## 目录结构

```text
AlphaLens/
├── src/
│   ├── cli.py                       # 统一 CLI：ingest / refresh-metrics / doctor / fetch / stats / search / ask / chat / serve / eval / eval-extraction
│   ├── core/                        # 【领域无关通用底座（静态单测锁死零金融耦合）】
│   │   ├── domain.py                # DomainPlugin 插件抽象契约与内置 GeneralPlugin
│   │   ├── config.py                # pydantic-settings 配置中心
│   │   ├── llm/client.py            # AsyncOpenAI 封装（chat / chat_stream_with_tools / structured_output）
│   │   ├── embeddings/              # BaseEmbedder 抽象 + APIEmbedder(并发+退避重试) + LocalBGEEmbedder(可选本地推理)
│   │   ├── storage/sqlite_store.py  # SQLite WAL + RLock（documents / chunks / sessions / messages / traces）
│   │   ├── ingestion/               # 分层 PDF 表格保真解析(子进程防崩) + Parent-Child 切块 + 原子双写增量管道
│   │   ├── retrieval/               # QdrantVectorStore(RLock) + BM25Index(增量+快照) + APIReranker + HybridRetriever
│   │   └── agent/                   # ToolRegistry + ConversationMemory + AgentEngine(真流式TTFT) + Grounding核验器
│   ├── domains/
│   │   ├── registry.py              # 插件注册表与动态装配中心（装配 finance 与 core.domain.GeneralPlugin）
│   │   └── finance/                 # 金融领域插件（词典 / 动态元数据 / 溯源勾稽抽取 / 巨潮抓取 / 安全SQL与AST计算器）
│   ├── api/                         # FastAPI 异步 SSE 后端、后台入库队列与 AppContainer 生命周期管理
│   └── eval/                        # 冷/热检索消融、实体-数值绑定、安全对抗、独立金标抽取评测与成本账本
├── scripts/                         # 防泄题门禁审计脚本（validate_eval_dataset.py）与金标取证辅助脚本
├── web/                             # 原生轻量单页前端（HTML + CSS + ES6 POST-SSE）
├── eval_data/                       # 独立抽取金标、V2 无泄题检索消融集（60题）与端到端盲测集（42题）
├── eval_reports/                    # M5.2 抽取金标对比报告与 M5.3 完整评测/成本账本报告
├── tests/                           # 48 项 pytest 单元测试、架构红线测试与 API 集成测试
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

# 增量入库（支持单 PDF 或目录，重复文件自动 SHA-256 毫秒跳过）
python -m src.cli ingest data/pdfs --domain finance

# SQLite 与 Qdrant 一致性对账（带 --fix 自动修复漂移向量点）
python -m src.cli doctor --fix

# 启动 FastAPI 异步后端与原生单页前端
python -m src.cli serve --host 127.0.0.1 --port 8000
# 浏览器访问 http://127.0.0.1:8000 （API 文档：http://127.0.0.1:8000/docs）
```

### 3. 问答、单元测试与可复现评测

```bash
# 多步 Agent 命令行提问与交互多轮对话
python -m src.cli ask "2026Q3营业收入排名前三的是哪几家公司？"
python -m src.cli chat --domain finance

# 运行全量单元测试与架构解耦红线测试（48 项）
pytest tests/ -v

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

1. **抽取层个别复杂列对齐边界**：在坚持零手工 `OVERRIDE` 前提下，30 份财报 210 个字段仍存在 1 处残余错列（宁德时代 `2026Q3` `total_assets_yi` 误取上年末值）；后续可通过合并单元格坐标级对齐或按报告期正则显式锁定“本报告期末”列进一步收敛。
2. **超大年报尾部附注表格**：为平衡解析吞吐（300 页年报 < 30 秒），第 46 页后的审计附注默认采用高速纯文本入库而非逐页矢量边框抽表，如需对深层附注做精确单元格提取，可按需调大 `max_table_pages` 并走异步队列离线精解析。
3. **跨领域多插件实盘验证**：当前底座解耦已通过静态红线单测与自定义测试插件热挂载验证，但生产真实语料目前仅跑完金融领域（`finance`）；下一步计划接入真实第二垂直领域插件（如学术论文分析）并补齐跨领域检索的 `domain` 强隔离。
4. **单机存储向分布式扩展**：当前采用 Qdrant 本地嵌入式 + SQLite WAL，适合中小规模知识库单机部署；面向全市场数千家公司百万级分块演进时，可将 `QdrantVectorStore` 切至独立 Qdrant Server 集群、将 BM25 替换为 Elasticsearch / Qdrant Sparse Vectors，并将 SQLite 迁至 PostgreSQL + 独立任务队列。
