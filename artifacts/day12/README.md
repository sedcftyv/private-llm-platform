# Day 12：Prometheus 指标与脱敏结构化日志

## 完成内容

- 新增 `GET /metrics` Prometheus 文本接口；
- 每个 FastAPI 应用实例使用独立 `CollectorRegistry`，测试和多实例不会重复注册；
- 记录请求总数、错误、端到端延迟和活跃请求；
- 按固定端点和逻辑路由记录输入/输出 Token、路由次数和受控重试；
- 记录 RAG/报告的检索、重排、空召回、引用数量和输出校验失败；
- 输出单行 JSON 请求日志，默认写入 stderr；
- 自动删除仅供中间件传递的内部错误码响应头；
- 未知 URL 统一归入 `endpoint="other"`，防止路径造成标签高基数；
- 客户端请求 ID 最长接受 128 字符，超长值会替换为服务端 UUID；
- 单元测试确认日志不包含问题或答案正文。

## 指标清单

```text
llm_gateway_requests_total
llm_gateway_request_errors_total
llm_gateway_request_duration_seconds
llm_gateway_active_requests
llm_gateway_input_tokens_total
llm_gateway_output_tokens_total
llm_gateway_route_total
llm_gateway_retries_total
rag_retrieval_duration_seconds
rag_rerank_duration_seconds
rag_empty_retrieval_total
rag_citations_per_response
rag_output_validation_failures_total
```

允许的标签来自固定集合：`endpoint`、`method`、`status_code`、`error_code` 和
`route`。`request_id`、问题、答案、用户 ID、文档 ID 和文档内容都不会成为标签。

## 真实模型验收

真实请求：`供应商发生安全事件后多久通知公司？`

Qwen3-4B 正确回答“四小时内通知公司安全团队”，网关记录：

| 字段 | 结果 |
| --- | ---: |
| 路由 | `qwen3-fast` |
| HTTP 状态 | 200 |
| 输入 Token | 404 |
| 输出 Token | 18 |
| 召回候选 | 20 |
| 重排证据 | 5 |
| 响应携带引用 | 5 |
| 检索耗时 | 4190.51 ms |
| 重排耗时 | 3516.68 ms |
| 生成耗时 | 358.03 ms |
| 总耗时 | 8067.29 ms |

本次请求在网关重启后触发 BGE 模型冷加载，因此检索和重排延迟不代表热缓存性能。
Day 13 将使用独立 benchmark 做容量与 SLO 分析。

筛选后的真实指标见 [`metrics-snapshot.txt`](metrics-snapshot.txt)，对应 JSON 日志见
[`structured-log.jsonl`](structured-log.jsonl)。日志中不存在原始问题、生成答案或
任何证据正文。

## 使用方法

启动服务：

```bash
./scripts/start_vllm_o0.sh
./scripts/start_gateway.sh
```

抓取指标：

```bash
curl http://127.0.0.1:8080/metrics
```

Prometheus 抓取配置示例：

```yaml
scrape_configs:
  - job_name: private-llm-gateway
    static_configs:
      - targets: ["127.0.0.1:8080"]
```

## 验证命令

```bash
uv lock --check
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
curl http://127.0.0.1:8080/metrics
```

## 已知限制

- 当前 Registry 保存在单进程内存中，多 worker 部署需要 Prometheus multiprocess
  模式或按实例独立抓取；
- `/metrics` 尚未配置鉴权，生产网络应通过反向代理或防火墙限制访问；
- 流式 Chat 的中间件耗时和活跃请求只覆盖响应建立阶段，不覆盖客户端消费完整流的时间；
- 流式响应的最终 Token 用量未在当前网关层解析；
- 指标与日志用于运行监控，不代替 Day 9～11 的离线效果评测。
