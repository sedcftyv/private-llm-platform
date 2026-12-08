# Day 6：带引用的 RAG 问答

## 完成内容

- 新增 `POST /v1/knowledge/chat`；
- 延迟加载持久化 FAISS 索引；
- 串联 Embedding Top-20 召回、Cross-Encoder Top-5 重排和 Qwen3-4B 生成；
- 构建带 `[1]`、`[2]` 编号的证据 Prompt；
- 要求模型仅根据资料回答，资料不足时明确拒答；
- 在系统提示中将文档明确标为数据，降低文档内指令被执行的风险；
- 返回答案、引用、两阶段排序元数据、Token 用量和分阶段延迟；
- 为正常回答、零证据拒答、非法模型和流式请求增加测试。

## 真实链路结果

问题：`住宿费超标需要提交哪些材料，并经过谁审批？`

回答：

> 住宿费超标需要提交书面情况说明，附酒店价格或满房证明，并由部门负责人和财务
> 负责人审批。[1]

第一引用为《差旅报销制度》的“住宿费超标处理”片段：

| 字段 | 数值 |
| --- | ---: |
| 召回排名 | 1 |
| 最终排名 | 1 |
| 召回分数 | 0.735905 |
| 重排分数 | 0.999658 |

Token 用量：Prompt `406`、Completion `29`、总计 `435`。完整热缓存响应见
[`rag-result.json`](rag-result.json)，烟雾测试摘要见
[`rag-smoke-test.txt`](rag-smoke-test.txt)。

## 延迟观察

| 阶段 | 冷启动请求 | 热缓存请求 |
| --- | ---: | ---: |
| 召回 | 7006.03 ms | 11.13 ms |
| 重排 | 5674.54 ms | 175.76 ms |
| 生成 | 782.58 ms | 561.66 ms |
| 总计 | 13463.54 ms | 748.79 ms |

冷启动包含 CPU Embedding 与 Reranker 模型首次加载。这里只记录单次功能验收结果，
不能替代 Day 13 的重复性能测试或作为吞吐结论。

## 验证命令

```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
./scripts/start_vllm_o0.sh
./scripts/start_gateway.sh
.venv/bin/python scripts/rag_smoke_test.py
```

结果：Ruff 通过，`23 passed`，真实 RAG 烟雾测试连续两次通过。

## 已知限制

- 当前只支持非流式、单轮知识问答；
- 知识库仅有 7 个示例片段，尚未建立“资料不足”的相关性阈值；
- 接口会返回送入 Prompt 的全部 Top-5 证据，尚未验证答案实际引用了哪些编号；
- CPU Reranker 通过进程内锁串行执行，之后需要进行并发容量测试；
- 当前 Prompt 注入防护是文本约束，不等同于完整的内容安全和权限控制。
