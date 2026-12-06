# AlphaLens 财务指标抽取独立金标评测报告

## 一、总体指标

- 金标文档数：**30** | 落表覆盖数：**29**
- 字段级总准确率：**184 / 210 (87.62%)**
- 非空字段召回准确率：**183 / 209 (87.56%)**
- 错误归因分布：`{'missing_field': 13, 'value_mismatch': 5, 'sign_error': 1, 'missing_row': 1}`

## 三、各字段细分准确率

| 字段 | 匹配 / 总数 | 字段准确率 | 非空召回率 |
|---|---:|---:|---:|
| `revenue_yi` | 28 / 30 | 93.33% | 93.33% |
| `net_profit_yi` | 28 / 30 | 93.33% | 93.33% |
| `deducted_profit_yi` | 26 / 30 | 86.67% | 86.21% |
| `cashflow_yi` | 26 / 30 | 86.67% | 86.67% |
| `total_assets_yi` | 27 / 30 | 90.00% | 90.00% |
| `roe` | 25 / 30 | 83.33% | 83.33% |
| `eps` | 24 / 30 | 80.00% | 80.00% |

## 四、当前残余错误明细

| 公司 | 报告期 | 字段 | 错误类型 | 金标值 | 预测值 |
|---|---|---|---|---:|---:|
| 美的集团 (000333) | 2025A | `deducted_profit_yi` | `missing_field` | `412.67` | `None` |
| 美的集团 (000333) | 2025A | `cashflow_yi` | `missing_field` | `533.46` | `None` |
| 美的集团 (000333) | 2025A | `total_assets_yi` | `missing_field` | `6087.92` | `None` |
| 美的集团 (000333) | 2025A | `roe` | `missing_field` | `19.7` | `None` |
| 美的集团 (000333) | 2025A | `eps` | `missing_field` | `5.8` | `None` |
| 宁德时代 (300750) | 2026Q3 | `total_assets_yi` | `value_mismatch` | `11831.74` | `9748.28` |
| 中信证券 (600030) | 2025A | `deducted_profit_yi` | `missing_field` | `303.03` | `None` |
| 中信证券 (600030) | 2025A | `cashflow_yi` | `missing_field` | `741.04` | `None` |
| 中信证券 (600030) | 2025A | `roe` | `missing_field` | `10.59` | `None` |
| 中信证券 (600030) | 2025A | `eps` | `missing_field` | `1.96` | `None` |
| 中信证券 (600030) | 2026Q3 | `eps` | `sign_error` | `2.01` | `-25.0` |
| 隆基绿能 (601012) | 2025A | `*` | `missing_row` | `ROW_EXISTS` | `None` |
| 隆基绿能 (601012) | 2026Q3 | `deducted_profit_yi` | `missing_field` | `-55.33` | `None` |
| 隆基绿能 (601012) | 2026Q3 | `cashflow_yi` | `missing_field` | `-34.67` | `None` |
| 隆基绿能 (601012) | 2026Q3 | `roe` | `missing_field` | `-9.33` | `None` |
| 隆基绿能 (601012) | 2026Q3 | `eps` | `missing_field` | `-0.62` | `None` |
| 工商银行 (601398) | 2026Q3 | `revenue_yi` | `value_mismatch` | `6671.37` | `2209.74` |
| 工商银行 (601398) | 2026Q3 | `net_profit_yi` | `value_mismatch` | `2856.4` | `1119.58` |
| 工商银行 (601398) | 2026Q3 | `roe` | `value_mismatch` | `9.33` | `10.75` |
| 工商银行 (601398) | 2026Q3 | `eps` | `value_mismatch` | `0.78` | `0.3` |
