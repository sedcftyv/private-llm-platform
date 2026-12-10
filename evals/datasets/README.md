# 固定评测集

`knowledge_eval.jsonl` 是后续检索、重排、生成和回归门禁共用的版本化基线。当前包含
40 条人工审阅样本，数据均基于本仓库中的虚构企业制度，不包含真实员工或企业信息。

## 覆盖范围

| 类别 | 数量 | 主要检查目标 |
| --- | ---: | --- |
| `single_document_fact` | 14 | 单个制度片段中的事实 |
| `exact_value` | 8 | 时间、金额、长度等精确条件 |
| `policy_disambiguation` | 6 | 相似规则和适用范围的区分 |
| `multi_document_synthesis` | 4 | 跨制度事实组合 |
| `unanswerable` | 5 | 资料不足时拒答，不编造 |
| `report_generation` | 3 | 多事实、带引用的结构化报告 |

前 30 条属于开发集，可用于调参和失败分析；后 10 条属于测试集，应保留用于回归结果
报告，避免针对测试问题逐条调整检索或 Prompt。

## 字段约定

- `relevant_document_ids`、`relevant_chunk_ids`：检索和引用的金标准；
- `required_facts`：答案必须覆盖的原子事实；
- `forbidden_facts`：答案中不应出现的错误或无依据事实；
- `should_abstain`：资料不足时必须为 `true`，且证据和必要事实列表必须为空；
- `reference_answer`：人工参考答案，不要求模型逐字匹配；
- `split`：固定为 `dev` 或 `test`，新增样本不得通过移动旧样本改变历史结果。

## 校验

从项目根目录运行：

```bash
.venv/bin/python scripts/validate_evaluation_dataset.py
```

校验器会重新分块 `documents/`，因此文档内容或分块规则改变后，失效的证据标签会立即
报错。修改数据集时还应运行完整单元测试；Day 9/10 会在此基线上分别增加检索、重排
和生成指标。

## 检索与重排评测

运行 Day 9 评测：

```bash
.venv/bin/python scripts/evaluate_retrieval.py
```

Recall@K 表示每题进入 Top-K 的相关分块数除以该题全部相关分块数，报告中的总体值为
所有可回答题目的宏平均。MRR 只关注首个相关分块，NDCG 使用二元相关性并奖励多个
相关分块靠前排列。无答案样本没有金标准分块，因此不参与这些排名指标。

## 生成评测

Day 10 将网关原始响应与评分结果分开保存。运行真实模型：

```bash
.venv/bin/python scripts/evaluate_generation.py
```

离线重评分：

```bash
.venv/bin/python scripts/evaluate_generation.py \
  --responses-input artifacts/day10/generation-responses.jsonl
```

必要事实使用中文归一化和可审计的模糊匹配，每条结果保留分数与命中句；禁止事实使用
更严格的顺序相似度并识别否定表达。引用指标直接比较响应引用和人工标注的金标准
`chunk_id`。这些确定性规则适合版本回归，但不能替代对边界样本的人工复核。

## 回归门禁

Day 11 使用版本化 TOML 策略连接检索与生成报告：

```bash
.venv/bin/python scripts/run_regression_gate.py
```

命令输出逐指标实际值、阈值和 PASS/FAIL，并按固定优先级为失败样本分配主要原因。
调整门槛必须修改 `evals/regression_thresholds.toml` 并经过代码审查，不能只为让当前
结果通过而临时降低阈值。
