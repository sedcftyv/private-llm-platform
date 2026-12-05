# Day 5：Reranker

## 完成内容

- 接入 `BAAI/bge-reranker-base` Cross-Encoder，默认在 CPU 上按需加载；
- 实现 FAISS 候选召回后重排，并保留召回分数、重排分数和两个排名；
- 新增 `POST /v1/rerank`，支持字符串或带元数据的文档对象；
- 使用 sigmoid 将模型原始 logits 映射到 `[0, 1]`；
- 为排序、参数校验和错误响应增加快速单元测试；
- 使用真实模型完成知识库链路和网关接口验收。

## 真实知识库实验

运行环境为 CPU，索引只有 7 个示例片段，因此使用全部 7 个候选模拟计划中的
Top-20 召回，并保留 Top-5。完整结果见
[`rerank-result.json`](rerank-result.json)。

查询：`住宿费超标需要提交哪些证明并经过谁审批？`

| 最终排名 | 召回排名 | 片段 | 召回分数 | 重排分数 |
| ---: | ---: | --- | ---: | ---: |
| 1 | 1 | 住宿费超标处理 | 0.748624 | 0.999637 |
| 2 | 3 | 报销时限 | 0.585091 | 0.734147 |
| 3 | 2 | 住宿标准 | 0.598500 | 0.717621 |
| 4 | 4 | 适用范围 | 0.486588 | 0.705066 |
| 5 | 7 | 安全事件报告 | 0.330614 | 0.000210 |

本次热缓存运行耗时为：Embedding + FAISS 召回 `3856.10 ms`、重排
`2777.66 ms`、总计 `6633.76 ms`。这些数字来自单次 CPU 运行，只用于功能验证，
不能当作正式吞吐或延迟基准。

另一个更宽泛的查询 `住宿费超过标准后应该怎么报销？` 中，“住宿标准”和
“住宿费超标处理”分别保持第 1、2 名，但无关安全条款被显著降权。这说明单个样例
不能证明 Reranker 必然改善排序；Day 9 将使用固定评测集比较 Recall@K 和 MRR。

## 接口验收

真实 `/v1/rerank` 请求包含一般住宿条款、超标处理条款和账号安全条款。超标处理
条款排名第 1，归一化分数为 `0.999328`，验收通过。原始摘要见
[`reranker-smoke-test.txt`](reranker-smoke-test.txt)。

## 验证命令

```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
.venv/bin/python scripts/rerank_knowledge_base.py \
  '住宿费超标需要提交哪些证明并经过谁审批？' \
  --index data/knowledge_base --retrieve-limit 7 --top-n 5
./scripts/start_gateway.sh
.venv/bin/python scripts/reranker_smoke_test.py
```

结果：Ruff 通过，`20 passed`，真实知识库重排和真实接口验收通过。

## 已知限制

- CPU 首次运行包含模型下载和冷启动，延迟明显高于热缓存运行；
- 网关进程内使用锁保护模型加载和推理，同一 Reranker 实例会串行处理请求；
- 当前知识库仅 7 个示例片段，排序收益需要 Day 8/9 的评测集量化；
- `/v1/rerank` 是本项目自定义接口，不是 OpenAI-compatible 标准端点。
