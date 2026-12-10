# Private LLM Platform

基于 vLLM、Qwen3-4B、RAG、评测与监控的私有化大模型平台项目。

当前进度：Day 13 已完成——FastAPI 网关支持逻辑模型注册、fast/reasoning
能力路由、BGE Embedding、FAISS 检索、BGE Cross-Encoder 重排、带引用的 RAG
问答、分层评测、回归门禁，以及 Prometheus 指标和脱敏结构化日志。

完整计划见
[`vllm_serving_lab_project_plan.md`](vllm_serving_lab_project_plan.md)。

## Day 1

### 1. 采集环境信息

```bash
./scripts/capture_environment.sh
```

结果保存到 `artifacts/day1/environment.txt`。

### 2. 启动 vLLM

```bash
./scripts/start_vllm_o0.sh
```

服务默认监听 `127.0.0.1:8000`，使用 Qwen3-4B、FP16、4096 Token
上下文和 O0 eager 模式。

### 3. 运行烟雾测试

在另一个终端执行：

```bash
/home/aida/vllm/.venv/bin/python scripts/smoke_test.py
```

成功标准：

- `/health` 返回 HTTP 200；
- `/v1/models` 包含 `qwen3-4b`；
- `/v1/chat/completions` 返回非空文本；
- 服务日志中没有 OOM、dtype 或模型架构错误。

Day 1 实测结果见 [`artifacts/day1/README.md`](artifacts/day1/README.md)。

## Day 2

安装网关开发环境：

```bash
uv sync --dev
```

先启动 Day 1 的 vLLM 服务，再启动网关：

```bash
./scripts/start_vllm_o0.sh
./scripts/start_gateway.sh
```

网关监听 `127.0.0.1:8080`，上游 vLLM 地址为 `127.0.0.1:8000`。

运行测试：

```bash
.venv/bin/python -m pytest -v
.venv/bin/python scripts/gateway_smoke_test.py
```

Day 2 实测结果见 [`artifacts/day2/README.md`](artifacts/day2/README.md)。

## Day 3

逻辑模型配置位于
[`models.toml`](src/private_llm_platform/gateway/models.toml)：

| 客户端模型名 | vLLM 模型名 | Thinking | 超时 |
| --- | --- | --- | --- |
| `qwen3-fast` | `qwen3-4b` | 关闭 | 60 秒 |
| `qwen3-reasoning` | `qwen3-4b` | 开启 | 120 秒 |

网关会强制应用路由配置，因此客户端不能通过
`chat_template_kwargs.enable_thinking` 改变逻辑模型的语义。可通过以下接口查看逻辑模型：

```bash
curl http://127.0.0.1:8080/v1/models
```

发送普通问答请求：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-fast",
    "messages": [{"role": "user", "content": "解释模型网关"}]
  }'
```

将 `model` 改为 `qwen3-reasoning` 即可启用思考模式。响应头包含
`x-model-route`、`x-upstream-model` 和 `x-thinking-enabled`，用于确认实际路由。

运行 Day 3 真实模型验收：

```bash
.venv/bin/python scripts/gateway_smoke_test.py
```

也可以通过 `LLM_MODEL_REGISTRY_PATH` 指向自定义 TOML 注册表。Day 3 实测结果见
[`artifacts/day3/README.md`](artifacts/day3/README.md)。

## Day 4

Embedding 使用 `BAAI/bge-small-zh-v1.5`，固定在 CPU 上运行，避免与 Qwen3-4B
争用 GPU。项目使用 CPU-only PyTorch wheel，不安装 CUDA、cuDNN 或 Triton 依赖。

构建示例知识库：

```bash
.venv/bin/python scripts/build_knowledge_base.py documents \
  --output data/knowledge_base
```

查询 FAISS 索引：

```bash
.venv/bin/python scripts/search_knowledge_base.py \
  '住宿费超标时需要提交什么材料并经过谁审批？' \
  --index data/knowledge_base \
  --limit 5
```

网关还提供 OpenAI-compatible Embedding 接口：

```bash
curl http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bge-small-zh-v1.5",
    "input": ["住宿费超标如何处理？", "账号异常登录怎么办？"]
  }'
```

接口支持字符串或字符串数组，以及 `float`、`base64` 两种编码格式。Embedding
模型路径可用 `EMBEDDING_MODEL_PATH` 修改，设备可用 `EMBEDDING_DEVICE` 修改；默认
配置坚持使用 CPU。

Day 4 实测结果见 [`artifacts/day4/README.md`](artifacts/day4/README.md)。

## Day 5

Reranker 使用 `BAAI/bge-reranker-base`，与 Embedding 一样默认在 CPU 上运行。
检索链路先用 FAISS 召回最多 20 个候选，再用 Cross-Encoder 对问题和候选文本逐对
打分并保留前 5 个。结果同时保留 `retrieval_score`、`rerank_score`、
`retrieval_rank` 和最终 `rank`，便于后续失败归因。

运行真实知识库重排：

```bash
.venv/bin/python scripts/rerank_knowledge_base.py \
  '住宿费超标需要提交哪些证明并经过谁审批？' \
  --index data/knowledge_base \
  --retrieve-limit 20 \
  --top-n 5
```

启动网关后，可以直接调用 Reranker 接口：

```bash
curl http://127.0.0.1:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bge-reranker-base",
    "query": "住宿费超标后需要什么材料和审批？",
    "documents": [
      {"id": "normal", "text": "住宿费在标准以内凭发票报销。"},
      {"id": "exception", "text": "住宿费超标需提交说明和证明并经过审批。"}
    ],
    "top_n": 2,
    "return_documents": true
  }'
```

运行真实接口验收：

```bash
./scripts/start_gateway.sh
# 在另一个终端执行
.venv/bin/python scripts/reranker_smoke_test.py
```

可通过 `RERANKER_MODEL_PATH`、`RERANKER_DEVICE`、
`RERANKER_MAX_LENGTH` 和 `RERANKER_BATCH_SIZE` 修改运行配置。Day 5 实测结果和
已知限制见 [`artifacts/day5/README.md`](artifacts/day5/README.md)。

## Day 6

`POST /v1/knowledge/chat` 将 Day 4/5 的组件串成完整 RAG 链路：

```text
问题 → FAISS Top-20 → BGE Reranker Top-5 → 编号证据 Prompt
     → qwen3-fast / Qwen3-4B → 答案、引用、Token 与分阶段延迟
```

先启动 vLLM 和网关：

```bash
./scripts/start_vllm_o0.sh
./scripts/start_gateway.sh
```

发送知识问答请求：

```bash
curl http://127.0.0.1:8080/v1/knowledge/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "住宿费超标需要提交哪些材料，并经过谁审批？"
  }'
```

返回值包含带编号的答案、与编号一致的引用、召回与重排轨迹、Token 用量和分阶段
延迟。运行真实链路验收：

```bash
.venv/bin/python scripts/rag_smoke_test.py
```

可通过 `KNOWLEDGE_BASE_PATH`、`RAG_MODEL_ROUTE`、`RAG_RETRIEVE_LIMIT`、
`RAG_TOP_N` 和 `RAG_MAX_TOKENS` 调整服务端配置。默认固定使用
`qwen3-fast`，不接受客户端流式 RAG 请求。实测结果见
[`artifacts/day6/README.md`](artifacts/day6/README.md)。

## Day 7

`POST /v1/report/generate` 根据主题、报告模板和文档范围生成结构化报告。默认使用
`qwen3-reasoning`，只检索 `document_ids` 指定的文档，并返回以下固定字段：

```text
title, summary, findings, risks, recommendations, citations
```

请求示例：

```bash
curl http://127.0.0.1:8080/v1/report/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "topic": "差旅住宿报销流程与合规风险",
    "template": {
      "title": "差旅住宿制度分析",
      "instructions": "总结报销材料、超标审批流程、违规风险和改进建议。"
    },
    "document_ids": ["travel-policy"]
  }'
```

网关使用 Chat Completions JSON Mode 约束合法 JSON，再使用 Pydantic 检查字段、长度、
重复项、模板标题和引用范围。首次校验失败时只重试一次；响应中的
`format_retry_count` 记录本次请求的重试次数，进程内
`report_format_retry_total` 为 Day 12 Prometheus 指标预留累计值。

真实链路验收：

```bash
.venv/bin/python scripts/report_smoke_test.py
```

可通过 `REPORT_MODEL_ROUTE`、`REPORT_RETRIEVE_LIMIT`、`REPORT_TOP_N` 和
`REPORT_MAX_TOKENS` 修改配置。实测结果见
[`artifacts/day7/README.md`](artifacts/day7/README.md)。

## Day 8

固定评测集位于
[`evals/datasets/knowledge_eval.jsonl`](evals/datasets/knowledge_eval.jsonl)，
包含 40 条样本，按 `dev=30`、`test=10` 固定划分。覆盖单文档事实、跨文档综合、
精确数值、相似制度区分、无答案拒答和结构化报告六类任务。

每条样本包含参考答案、相关文档/分块、必要事实、禁止事实和拒答标签。运行以下命令
可同时校验 JSONL Schema、样本 ID 唯一性、拒答约束，以及证据标签与当前文档分块的
一致性：

```bash
.venv/bin/python scripts/validate_evaluation_dataset.py
```

Day 8 将示例知识库扩展为 8 份制度文档、31 个确定性分块，并重建了 FAISS 索引。
数据集设计和维护方法见
[`evals/datasets/README.md`](evals/datasets/README.md)，实测结果见
[`artifacts/day8/README.md`](artifacts/day8/README.md)。

## Day 9

离线评测器使用 Day 8 的证据标签，分别计算 FAISS 召回和 BGE 重排后的
Recall@1/5/20、MRR、NDCG@1/5/20、文档 MRR、Top-5 命中率和空召回率：

```bash
.venv/bin/python scripts/evaluate_retrieval.py
```

默认对全部 40 条样本运行，其中 35 条可回答样本参与排名指标，5 条无答案样本作为
排除项单独计数。完整报告写入
`artifacts/day9/retrieval-evaluation.json`；也可以使用 `--split dev` 或
`--split test` 单独评测固定分割。

本次真实 CPU 评测中，重排将整体 MRR 从 `0.900000` 提升到 `1.000000`，
Recall@5 从 `0.928571` 提升到 `0.992857`。指标定义、弱项分析和完整结果见
[`artifacts/day9/README.md`](artifacts/day9/README.md)。

## Day 10

生成评测器通过真实网关运行 37 条 RAG 问答和 3 条结构化报告，保存原始响应后计算
必要事实覆盖、禁止事实、引用存在/有效性、金标准引用精确率与召回率、拒答准确率和
Schema 通过率：

```bash
./scripts/start_vllm_o0.sh
./scripts/start_gateway.sh
.venv/bin/python scripts/evaluate_generation.py
```

原始响应保存在 `artifacts/day10/generation-responses.jsonl`。调整评分阈值时可以离线
重算，无需再次调用 GPU：

```bash
.venv/bin/python scripts/evaluate_generation.py \
  --responses-input artifacts/day10/generation-responses.jsonl
```

本次 40 条真实请求全部成功；必要事实微平均覆盖率为 `0.864865`，拒答准确率、引用
有效率和 Schema 通过率均为 `1.000000`。评分口径、弱项和边界见
[`artifacts/day10/README.md`](artifacts/day10/README.md)。

## Day 11

版本化门禁策略位于
[`evals/regression_thresholds.toml`](evals/regression_thresholds.toml)。以下命令读取
Day 9/10 的真实报告，执行 10 项质量阈值检查，并为每个未完全通过的样本分配一个
主要失败原因：

```bash
.venv/bin/python scripts/run_regression_gate.py
```

门禁通过时退出码为 `0`，任一指标失败时返回 `1`，可直接用于 CI。本次基线 10/10
检查通过；40 条样本中 27 条完全通过，12 条归因为 `GENERATION_OMISSION`，1 条归因
为 `CITATION_ERROR`。完整规则和结果见
[`artifacts/day11/README.md`](artifacts/day11/README.md)。

## Day 12

网关在 `GET /metrics` 暴露应用私有 Prometheus Registry，覆盖请求量、错误、延迟、
活跃请求、Token、路由、重试、检索/重排阶段延迟、空召回、引用数和输出校验失败：

```bash
curl http://127.0.0.1:8080/metrics
```

每个请求还会输出单行 JSON 日志，包含请求 ID、固定端点、逻辑路由、状态、Token、
阶段延迟和候选数量。日志不记录问题、答案、API Key 或文档正文；Prometheus 标签只
使用固定端点、路由、状态码和稳定错误码。真实验收结果见
[`artifacts/day12/README.md`](artifacts/day12/README.md)。

## Day 13

容量实验使用 `vllm bench serve` 对 Qwen3-4B 进行 O0 并发扫描、O0/O2 对照和
Prefix Cache 对照。完整矩阵包含 24 个样本、2400 个请求，并保存逐请求原始 JSON、
GPU 遥测和机器可读汇总：

```bash
.venv/bin/python scripts/run_day13_benchmarks.py
.venv/bin/python scripts/summarize_day13_benchmarks.py
```

本次 2080 Ti 实测中，O0 在并发 32 时仍满足成功率 100%、P95 TTFT ≤ 2 秒、
P95 TPOT ≤ 100 ms；O2 在并发 8 时比 O0 吞吐低 15.15%，共享 512 Token 前缀
开启缓存后吞吐提高 46.81%。完整实验口径、限制和结果见
[`artifacts/day13/README.md`](artifacts/day13/README.md)。
