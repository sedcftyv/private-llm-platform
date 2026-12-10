# Day 11：失败归因与质量回归门禁

## 完成内容

- 新增版本化 TOML 阈值策略，避免门禁参数散落在代码中；
- 同时读取 Day 9 检索报告、Day 10 生成报告和原始响应；
- 输出每项指标的来源路径、比较符、阈值、实际值和 PASS/FAIL；
- 任一检查失败时命令返回非零退出码，可直接接入 CI；
- 为每个未完全通过的样本分配一个主要失败原因；
- 报告具体漏答事实、缺失证据、引用召回率和 HTTP 状态；
- 将当前真实基线加入 pytest，指标回退会使测试失败；
- 不使用 LLM Judge，归因规则完全确定且可审计。

## 回归门禁结果

本次状态：`PASS`，10/10 检查通过。

| 检查项 | 阈值 | 实际值 | 结果 |
| --- | ---: | ---: | --- |
| FAISS Recall@5 | >= 0.90 | 0.928571 | PASS |
| FAISS MRR | >= 0.80 | 0.900000 | PASS |
| Rerank Recall@5 | >= 0.98 | 0.992857 | PASS |
| 必要事实覆盖率 | >= 0.85 | 0.864865 | PASS |
| 禁止事实命中数 | == 0 | 0 | PASS |
| 引用精确率 | >= 0.90 | 0.928095 | PASS |
| 引用有效率 | == 1.00 | 1.000000 | PASS |
| 拒答准确率 | >= 0.85 | 1.000000 | PASS |
| Schema 通过率 | >= 0.98 | 1.000000 | PASS |
| 请求成功率 | == 1.00 | 1.000000 | PASS |

阈值定义见
[`../../evals/regression_thresholds.toml`](../../evals/regression_thresholds.toml)，完整机器
可读结果见 [`regression-report.json`](regression-report.json)。

## 失败归因结果

逐样本严格检查中，27/40 条完全通过，13 条具有明确主因：

| 主要原因 | 数量 | 说明 |
| --- | ---: | --- |
| `GENERATION_OMISSION` | 12 | 金标准证据已进入上下文，但答案省略必要事实 |
| `CITATION_ERROR` | 1 | 答案事实完整，但未引用全部金标准证据 |

唯一引用错误为测试集 `case-032`：酒店费与业务餐费的事实均已回答，但只引用 4 个金
标准分块中的 3 个，引用召回率为 `0.75`。

省略错误主要集中在流程的附加条件。例如 `case-016` 回答了“十个工作日”，但省略
超期说明和部门负责人审批；`case-021` 回答了供应商“四小时内通知”，但省略影响
范围、处置进展和根因分析。报告中直接保存了每条样本的具体 `missing_required_facts`。

## 归因优先级

同一样本可能同时违反多个规则，只分配一个主要原因，顺序如下：

```text
TIMEOUT / BACKEND_ERROR
→ FORMAT_ERROR
→ RETRIEVAL_MISS
→ RERANK_FAILURE
→ CONTEXT_INSUFFICIENT
→ HALLUCINATION
→ CITATION_ERROR
→ GENERATION_OMISSION
```

`GENERATION_OMISSION` 是项目额外增加的类别，用来区分“有正确上下文但漏答”和“生成
了证据不支持的事实”。当前基线没有检索、重排、格式或服务失败，不代表这些分支未被
实现；对应逻辑由单元测试覆盖。

## 使用方法

运行门禁：

```bash
.venv/bin/python scripts/run_regression_gate.py
```

自定义输入或输出：

```bash
.venv/bin/python scripts/run_regression_gate.py \
  --retrieval-report artifacts/day9/retrieval-evaluation.json \
  --generation-report artifacts/day10/generation-evaluation.json \
  --responses artifacts/day10/generation-responses.jsonl \
  --policy evals/regression_thresholds.toml \
  --output artifacts/day11/regression-report.json
```

完整质量检查：

```bash
uv lock --check
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_regression_gate.py
```

## 边界

- 初始阈值来自单次真实基线，积累更多运行结果后才能估计正常波动范围；
- 事实和禁止事实判断继承 Day 10 确定性匹配规则的局限；
- 主因采用固定优先级，不表示其他次要问题不存在；
- 门禁检查质量回归，不替代线上监控、负载测试或人工业务验收；
- 修改模型、Prompt、文档、分块、检索参数或评分规则后，都应重新生成对应基线。
