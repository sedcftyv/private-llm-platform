# Day 7：结构化报告生成

## 完成内容

- 新增 `POST /v1/report/generate`；
- 请求包含报告主题、标题/补充要求模板和 `document_ids` 文档范围；
- FAISS 检索支持按文档 ID 过滤，并继续执行 Top-5 重排；
- 报告固定包含 `title`、`summary`、`findings`、`risks`、
  `recommendations` 和 `citations`；
- 使用 Chat Completions JSON Mode 约束合法 JSON；
- 使用 Pydantic 禁止额外字段、空值、重复项和过长列表；
- 校验报告标题与模板一致，引用只允许来自本次证据；
- 首次格式失败后只允许一次修复重试；
- 记录单请求 `format_retry_count` 和进程累计 `report_format_retry_total`；
- 使用 `qwen3-reasoning` 生成复杂分析报告。

## 真实模型结果

主题：`差旅住宿报销流程与合规风险`

模板标题：`差旅住宿制度分析`

文档范围：`travel-policy`

真实 Qwen3-4B 报告通过 Pydantic 校验，生成 3 条发现、3 条风险、3 条建议和 4 个
有效 `chunk_id` 引用。真实模型一次通过，因此 `format_retry_count=0`；一次修复成功
和两次失败后停止的路径由 mock 集成测试覆盖。

完整响应见 [`report-result.json`](report-result.json)，烟雾测试摘要见
[`report-smoke-test.txt`](report-smoke-test.txt)。

## 热缓存观察

| 阶段 | 延迟 |
| --- | ---: |
| 召回 | 10.90 ms |
| 重排 | 126.30 ms |
| 生成 | 7288.82 ms |
| 总计 | 7426.23 ms |

Token 用量：Prompt `693`、Completion `398`、总计 `1091`。这些是单次功能验收
结果，不代表正式性能基准。

## 验证命令

```bash
uv lock
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
./scripts/start_vllm_o0.sh
./scripts/start_gateway.sh
.venv/bin/python scripts/report_smoke_test.py
```

结果：Ruff 通过，`27 passed`，最终 Schema 的真实报告连续两次通过。

## 已知限制

- 当前报告模板只支持固定字段、标题和补充要求，不支持任意动态 Schema；
- `qwen3-reasoning` 在 2080 Ti 上生成报告约占总延迟的 98%；
- Pydantic 能验证格式和引用范围，不能证明每条分析都被引用内容充分支持；
- 当前重试累计值保存在单进程内存中，Day 12 再接入 Prometheus；
- 文档访问控制尚未实现，生产环境不能只依赖客户端传入的 `document_ids`。
