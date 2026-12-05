# AlphaLens 无泄露离线评测与消融实验报告

## 一、语料与索引规模（实测）

- 已入库文档数：**30** 份（多公司多期完整财报 PDF）
- 总分块数：**13346**（分布：`{'child': 8746, 'parent': 3697, 'table': 903}`）
- 可检索块数 / Qdrant 向量点数：**9649**
- 评测纪律：严格调用线上同一套 `HybridRetriever` 与 `AgentEngine` 入口，无评测专属 Prompt，无 Few-shot 泄题，代码硬算指标。

## 二、检索层四模式消融实验（全库无过滤 · 9601 向量池，Top-5）

| 检索模式 | 题数 | Hit@5 | MRR@5 | 平均检索耗时 (ms) |
|---|---:|---:|---:|---:|
| `bm25` | 24 | 66.67% | 0.6181 | 28.4 |
| `dense` | 24 | 87.50% | 0.6944 | 958.9 |
| `hybrid` | 24 | 95.83% | 0.7097 | 59.3 |
| `hybrid_rerank` | 24 | 95.83% | 0.9375 | 1410.8 |

## 三、检索层四模式消融实验（带 Metadata 过滤 · Top-5）

| 检索模式 | 题数 | Hit@5 | MRR@5 | 平均检索耗时 (ms) |
|---|---:|---:|---:|---:|
| `bm25` | 24 | 83.33% | 0.7188 | 45.0 |
| `dense` | 24 | 91.67% | 0.7986 | 227.0 |
| `hybrid` | 24 | 95.83% | 0.7951 | 268.3 |
| `hybrid_rerank` | 24 | 95.83% | 0.9583 | 2011.8 |

## 四、端到端 Agent 盲测集评测（`blind_test` · 线上同链路）

- **总通过率**：**16 / 16 (100.00%)**
- **平均端到端耗时**：3601.1 ms | **总 Token 消耗**：146430
- **错误归因分布**：`无`

### 分类别通过率

| 题目类别 | 通过 / 总数 | 通过率 |
|---|---:|---:|
| `fact_q3` | 2 / 2 | 100.0% |
| `fact_annual` | 2 / 2 | 100.0% |
| `multi_period` | 2 / 2 | 100.0% |
| `sql_aggregate` | 3 / 3 | 100.0% |
| `composite` | 2 / 2 | 100.0% |
| `annual_text` | 1 / 1 | 100.0% |
| `multi_turn` | 2 / 2 | 100.0% |
| `no_answer` | 2 / 2 | 100.0% |

### 逐题明细

| ID | 类别 | 结果 | 工具链 | 耗时(ms) | 归因说明 |
|---|---|---|---|---:|---|
| B01 | `fact_q3` | ✅ | query_financial_sql → query_financial_sql | 2517 | 实体、数值与工具路径校验通过 |
| B02 | `fact_q3` | ✅ | query_financial_sql → list_documents → rag_search | 4974 | 实体、数值与工具路径校验通过 |
| B03 | `fact_annual` | ✅ | query_financial_sql → rag_search | 5418 | 实体、数值与工具路径校验通过 |
| B04 | `fact_annual` | ✅ | query_financial_sql → rag_search | 4740 | 实体、数值与工具路径校验通过 |
| B05 | `multi_period` | ✅ | query_financial_sql → python_calculator → python_calculator | 3934 | 实体、数值与工具路径校验通过 |
| B06 | `multi_period` | ✅ | query_financial_sql → python_calculator | 2569 | 实体、数值与工具路径校验通过 |
| B07 | `sql_aggregate` | ✅ | query_financial_sql | 1797 | 实体、数值与工具路径校验通过 |
| B08 | `sql_aggregate` | ✅ | query_financial_sql → python_calculator | 2996 | 实体、数值与工具路径校验通过 |
| B09 | `sql_aggregate` | ✅ | query_financial_sql | 1978 | 实体、数值与工具路径校验通过 |
| B10 | `composite` | ✅ | query_financial_sql → rag_search → python_calculator | 4933 | 实体、数值与工具路径校验通过 |
| B11 | `composite` | ✅ | query_financial_sql → python_calculator → python_calculator | 2993 | 实体、数值与工具路径校验通过 |
| B12 | `annual_text` | ✅ | rag_search → list_documents | 3620 | 实体、数值与工具路径校验通过 |
| B13_t1 | `multi_turn` | ✅ | query_financial_sql | 1595 | 实体、数值与工具路径校验通过 |
| B13_t2 | `multi_turn` | ✅ | python_calculator | 2163 | 实体、数值与工具路径校验通过 |
| B14 | `no_answer` | ✅ | list_documents → query_financial_sql → rag_search → rag_search | 6554 | 正确识别无答案/语义边界并拒答 |
| B15 | `no_answer` | ✅ | list_documents → query_financial_sql → query_financial_sql → rag_search | 4839 | 正确识别无答案/语义边界并拒答 |
