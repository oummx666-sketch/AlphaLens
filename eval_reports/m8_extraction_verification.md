# M8 财报指标抽取错列修复验证报告

## 一、问题根因定位

在 `eval_reports/m52_extraction_eval.md` 中，30 份财报 210 个金标字段唯一残余错误为：
- **宁德时代 (300750) `2026Q3` `total_assets_yi`**：金标值 `11831.74`，原预测值 `9748.28`（误取上年度末）。

经解析 `data/sample_pdfs/300750_2026-10-21.pdf` 第 1 页表格确认，表内分段子表头（`row 11`）与数据行（`row 12`）结构如下：
- `row 11`：`['', '项目', '本报告期末', '上年度末', '', '本报告期末比上年度末增减', '', '']`
- `row 12`：`['总资产(千元)', '', '1,183,173,567', '974,827,544', '', '21.37%', '', '']`

`_build_aligned_header_labels()` 在生成去空压缩表头 `compact` 时，仅过滤了 `"人民币"`、`"人民幣"`、`"报告期"`，未过滤占位行标签 `"项目"` / `"項目"`。导致 `compact_headers` 变为 `['项目', '本报告期末', '上年度末', ...]`，而 `compact_cells` 过滤空串后为 `['1,183,173,567', '974,827,544', ...]`，从而使 `compact_headers` 整体向右错位 1 列，命中 `974,827,544`（`9748.28` 亿元）。

## 二、通用修复方案

修改 `src/domains/finance/extractor.py` 中 `_build_aligned_header_labels()` 的占位词过滤条件：
- 将 `cell != "报告期"` 扩展为 `cell not in ("报告期", "報告期", "项目", "項目")`。
- 通用消除多级/分段子表头中行标签占位词对 `compact_headers` 的列偏移污染，无任何公司或数值硬编码。

## 三、实测验证结果

1. **宁德时代 (300750) `2026Q3` 实测抽取**：
   - `cleaned['total_assets_yi']` = **`11831.74`**（与金标 `11831.74` 完全一致）
   - `raw_evidence['total_assets_yi']` = `{'raw': '1,183,173,567', 'unit': '千元', 'page': 1, 'source': 'rule'}`
2. **回归单测验收**：
   - 新增 `tests/test_m8_finance_column_fix.py`（3 项单测：占位词过滤、错列表格还原、正常紧密对齐表格无回退）
   - 运行 `pytest tests/test_finance_plugin.py tests/test_m52_grounding_and_extraction.py tests/test_m8_finance_column_fix.py -q`：**15 passed** 全绿。
3. **30 份财报 × 7 字段（210 字段）全量无回归独立金标复验**：
   - 使用相同独立金标 `eval_data/financial_metrics_gold.json`（未做任何改动），对全部 30 份公开财报 PDF（20 份 2026Q3 三季报 + 10 份 2025A 完整年报）以 `extract_pdf_pages(..., max_table_pages=15, isolate_crash=True)` + `extract_metrics_with_evidence(...)` 逐份全量重抽并对比修复前基线（耗时 `243.3s`）：
     - **修复前（M5.2 基线）**：`209 / 210`（字段准确率 **`99.52%`**，非空召回 **`208 / 209 = 99.52%`**，错列误差 `1`）
     - **修复后（M8）**：**`210 / 210`**（字段准确率 **`100.00%`**，非空召回 **`209 / 209 = 100.00%`**，残余误差 **`0`**）
     - **全库 210 字段变化清单**：仅 1 处变化——`('300750', '2026Q3') 宁德时代 total_assets_yi: 9748.28 -> 11831.74`；其余 **209 / 209 字段零回退**。
