# Private LLM Platform

在单张 22 GB RTX 2080 Ti 上构建的私有化大模型网关、RAG、评测回归与容量规划项目。
项目以 Qwen3-4B 和 vLLM 为生成后端，使用 FastAPI 提供统一 API，串联 BGE
Embedding、FAISS、BGE Reranker、带引用生成、结构化报告、Prometheus 指标和脱敏
日志，并用固定评测集与原始 benchmark 数据约束所有效果和性能结论。

> 当前进度：Day 15。代码、文档、干净环境复现、证据审计和面试演示材料已就绪。

## 结果概览

| 维度 | 实测结果 |
| --- | --- |
| 检索评测 | FAISS Recall@5 `0.928571`，重排后 `0.992857` |
| 排名评测 | MRR 从 `0.900000` 提升到 `1.000000` |
| 生成评测 | 必要事实微平均覆盖率 `0.864865` |
| 引用与拒答 | 引用有效率 `1.000000`，无答案拒答准确率 `1.000000` |
| 回归门禁 | 10/10 检查通过；主要弱项为 12 个 `GENERATION_OMISSION` |
| 容量 | O0 并发 32：`3.652 req/s`、`467.459 output tok/s` |
| 延迟 | 并发 32：P95 TTFT `774.540 ms`、P95 TPOT `61.704 ms` |
| 优化结论 | 此 Turing 环境 O2 吞吐比 O0 低 `15.15%` |
| Prefix Cache | 共享 512 Token 前缀时吞吐提高 `46.81%` |

完整口径见 [项目报告](report.md)，原始证据位于 `artifacts/day1`～`day14`。这些数字
只适用于本仓库记录的模型、硬件、长度和软件版本，不代表其他部署环境。

## 企业问题与项目目标

企业应用不能只解决“模型能生成文字”，还需要回答：业务如何选择模型能力、知识从
哪里来、答案是否有依据、升级后是否退化、请求是否可监控，以及单卡能承载多少负载。
本项目将生成模型包装为可治理的服务：

- 用逻辑模型路由隔离快速回答与 reasoning 能力；
- 用 Embedding 召回和 Reranker 将企业证据送入生成模型；
- 用引用、拒答和结构化 Schema 约束生成输出；
- 用离线评测、失败归因和回归门禁控制版本变更；
- 用指标、脱敏日志和容量实验支持运行与成本决策。

## 系统架构

```mermaid
flowchart LR
    Client[业务应用 / 演示客户端] --> Gateway[FastAPI 模型网关]

    Gateway --> Registry[逻辑模型注册与路由<br/>qwen3-fast / qwen3-reasoning]
    Registry --> VLLM[vLLM OpenAI-compatible Server<br/>Qwen3-4B FP16]

    Gateway --> Embed[BGE Embedding / CPU]
    Embed --> FAISS[(FAISS 知识索引)]
    FAISS --> Rerank[BGE Cross-Encoder Reranker / CPU]
    Rerank --> Prompt[编号证据与安全 Prompt]
    Prompt --> VLLM
    VLLM --> Validate[引用检查 / Pydantic Schema / 有限重试]
    Validate --> Gateway

    Gateway --> Metrics[Prometheus /metrics]
    Gateway --> Logs[脱敏 JSON 日志]

    Dataset[40 条固定评测集] --> Eval[检索与生成评测]
    Eval --> Gate[回归门禁与失败归因]
    Bench[vLLM Serving Benchmark] --> Capacity[并发 / SLO / GPU 遥测]
```

更详细的信任边界、在线链路和离线闭环见
[架构说明](docs/architecture.md)。

### 各模块与生成模型的关系

| 模块 | 职责 | 是否调用 Qwen3-4B |
| --- | --- | --- |
| 模型网关 | API、逻辑路由、超时、流式转发、统一错误 | 是，统一入口 |
| Embedding | 将文档和问题编码为向量 | 否，使用 BGE CPU 模型 |
| FAISS | 从知识库召回候选分块 | 否 |
| Reranker | 对问题—证据对进行精排 | 否，使用 Cross-Encoder |
| RAG | 构造编号证据 Prompt，生成答案和引用 | 是 |
| 报告生成 | JSON Mode、Pydantic 校验和一次受控重试 | 是 |
| 评测回归 | 对检索、事实、引用、拒答和格式评分 | 生成采样时调用 |
| 监控与容量 | 观测请求和测量服务能力 | 不改变模型输出 |

## 功能与 API

| 方法与路径 | 功能 |
| --- | --- |
| `GET /health`、`GET /ready` | 进程与生成后端就绪检查 |
| `GET /v1/models` | 逻辑模型、Embedding 和 Reranker 注册表 |
| `POST /v1/chat/completions` | OpenAI-compatible Chat，支持流式转发 |
| `POST /v1/embeddings` | 字符串或数组 Embedding，支持 float/base64 |
| `POST /v1/rerank` | 文档精排与可选原文返回 |
| `POST /v1/knowledge/chat` | 检索、重排、带引用问答与拒答 |
| `POST /v1/report/generate` | 基于指定文档的结构化报告 |
| `GET /metrics` | Prometheus 指标 |

逻辑路由配置在
[`src/private_llm_platform/gateway/models.toml`](src/private_llm_platform/gateway/models.toml)：
`qwen3-fast` 强制关闭 thinking，`qwen3-reasoning` 强制开启 thinking；客户端不能覆盖
该能力语义。

## 环境

本次结果来自以下环境：

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2080 Ti，22 GiB，Compute Capability 7.5 |
| 模型 | Qwen3-4B，FP16，最大上下文 4096 |
| 系统 | WSL2 Linux x86_64 |
| Python | 3.12.16 |
| vLLM | `0.33.0rc1.dev1051+gfd0c471b3.precompiled` |
| PyTorch/CUDA（vLLM 环境） | 2.14.0+cu130 / CUDA 13.0 |
| Embedding/Reranker | `BAAI/bge-small-zh-v1.5` / `BAAI/bge-reranker-base`，CPU |

完整快照见
[`artifacts/day1/environment.txt`](artifacts/day1/environment.txt)。项目环境使用 CPU-only
PyTorch，避免 BGE 模型占用生成 GPU；vLLM 使用独立 GPU 环境。

## 安装与模型准备

要求：Linux、NVIDIA 驱动、支持当前 GPU 的 vLLM 环境、`uv` 和 `curl`。

安装网关及测试依赖：

```bash
git clone git@github.com:sedcftyv/private-llm-platform.git
cd private-llm-platform
uv sync --dev
```

准备独立 vLLM 环境（安装方式应按 GPU 和官方兼容矩阵调整）：

```bash
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python vllm --torch-backend=auto
```

模型可以预先放在本地目录；例如使用 Hugging Face CLI：

```bash
uvx --from huggingface-hub hf download Qwen/Qwen3-4B \
  --local-dir /path/to/Qwen3-4B
```

复制示例配置并按机器修改路径：

```bash
cp .env.example .env
# 修改 VLLM_BIN、MODEL_DIR 和 BGE 模型路径
set -a
source .env
set +a
```

`.env` 不会提交 Git。若使用 Hugging Face 模型名，首次运行需要网络下载；离线部署应
提前下载并将 `EMBEDDING_MODEL_PATH`、`RERANKER_MODEL_PATH` 指向本地目录。

## 构建知识库

示例知识库包含 8 份企业制度文档和 31 个确定性分块：

```bash
.venv/bin/python scripts/build_knowledge_base.py documents \
  --output data/knowledge_base
```

索引目录是可重建产物，不提交 Git。可以先用命令行检查召回：

```bash
.venv/bin/python scripts/search_knowledge_base.py \
  '住宿费超标需要哪些材料和审批？' \
  --index data/knowledge_base --limit 5
```

## 启动

分别启动生成服务和网关：

```bash
./scripts/start_vllm_o0.sh
```

```bash
./scripts/start_gateway.sh
```

默认地址为 `127.0.0.1:8000` 和 `127.0.0.1:8080`。启动脚本支持 `.env.example` 中的
环境变量，不需要修改脚本源码。

### 一键演示

在没有服务占用 8000/8080 端口时执行：

```bash
./scripts/run_demo.sh
```

脚本会构建索引、启动两个服务、等待就绪、运行 7 组验收、保存证据，并在成功或失败
时清理子进程。默认覆盖 fast/reasoning 路由、带引用 RAG、无答案拒答、Prometheus、
回归门禁和容量结论。附加结构化报告演示：

```bash
./scripts/run_demo.sh --include-report
```

脚本默认拒绝接管已经占用端口的服务。确认现有 vLLM/网关属于当前项目且状态健康时，
可以显式复用；脚本不会终止复用的进程：

```bash
DEMO_REUSE_SERVICES=1 ./scripts/run_demo.sh
```

输出写入 `artifacts/day14/demo-output.json`；机器相关日志位于
`artifacts/day14/logs/`，默认不提交 Git。

## API 示例

普通 Chat：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-fast",
    "messages": [{"role": "user", "content": "解释模型网关"}],
    "temperature": 0,
    "max_tokens": 128
  }'
```

带引用知识问答：

```bash
curl http://127.0.0.1:8080/v1/knowledge/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"住宿费超标需要提交哪些材料，并经过谁审批？"}'
```

响应包含答案、引用、召回/重排排名、Token 用量和分阶段延迟。更多接口的真实验收样例
见 `artifacts/day3`～`day7`。

## 评测、失败归因与回归

固定数据集位于
[`evals/datasets/knowledge_eval.jsonl`](evals/datasets/knowledge_eval.jsonl)，共 40 条，
固定划分为 dev 30 条、test 10 条，其中 5 条要求拒答。每条样本记录参考答案、相关
文档/分块、必要事实、禁止事实和 `should_abstain`。

```bash
# 数据集与证据标签一致性
.venv/bin/python scripts/validate_evaluation_dataset.py

# FAISS 与 Reranker 离线评测
.venv/bin/python scripts/evaluate_retrieval.py

# 启动服务后采集 40 条真实生成结果
.venv/bin/python scripts/evaluate_generation.py

# 使用已保存响应离线重算评分
.venv/bin/python scripts/evaluate_generation.py \
  --responses-input artifacts/day10/generation-responses.jsonl

# 执行版本化回归门禁与失败归因
.venv/bin/python scripts/run_regression_gate.py
```

回归门禁策略位于
[`evals/regression_thresholds.toml`](evals/regression_thresholds.toml)。失败归因区分检索
漏召回、重排失败、生成遗漏、禁止事实、引用错误、拒答错误、格式错误和服务错误；
本次 13 个未完全通过样本中，12 个为生成遗漏，1 个为引用错误。

## 监控

`GET /metrics` 暴露请求量、错误、端到端延迟、活跃请求、Token、逻辑路由、重试、
检索/重排耗时、空召回、引用数和输出校验失败。请求日志采用单行 JSON，只记录固定
端点、路由、状态、Token、阶段耗时和候选数量。

问题、答案、API Key、用户 ID、文档正文和请求 ID 不会成为 Prometheus 标签；日志
不记录问题、答案或证据正文。生产环境仍应通过认证、网络策略和 TLS 限制 `/metrics`
及业务 API。

## 性能实验

Day 13 使用 `vllm bench serve` 测试固定 512 输入/128 输出负载：

```bash
.venv/bin/python scripts/run_day13_benchmarks.py
.venv/bin/python scripts/summarize_day13_benchmarks.py
```

每个正式配置运行 3 次、每次 100 请求，保存逐请求 JSON 和 GPU 遥测。O0 并发
1/4/8/16/32 全部满足“成功率 100%、P95 TTFT ≤ 2000 ms、P95 TPOT ≤ 100 ms”；
并发 32 是已测试范围内的推荐上限，不是硬件绝对极限。完整数据见
[`artifacts/day13/README.md`](artifacts/day13/README.md)。

## 测试

```bash
uv lock --check
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
```

快速单元/集成测试使用 mock backend，不加载真实生成模型。模型效果回归和性能测试与
日常测试分开，避免把昂贵、波动的 GPU 测试混入普通开发循环。

### 干净环境复现与证据审计

以下脚本在 `/tmp` 创建独立源码快照和全新 Python 3.12 虚拟环境，严格按 `uv.lock`
安装依赖，并执行 Ruff、pytest 和证据审计。它不会复用项目中的 `.venv`：

```bash
./scripts/verify_clean_reproduction.sh
```

只校验已保存的评测、benchmark 和文档数字时，不需要加载模型或 GPU：

```bash
.venv/bin/python scripts/audit_project.py
```

审计检查数据集规模、质量指标、回归门禁、24 个正式 benchmark 样本、2400 个请求和
简历数字的文档可追溯性。Day 15 结果见
[`artifacts/day15`](artifacts/day15/README.md)。面试讲解与演示顺序见
[`docs/interview_guide.md`](docs/interview_guide.md) 和
[`docs/demo_script.md`](docs/demo_script.md)。

## 项目结构

```text
private-llm-platform/
├── documents/                 # 8 份示例制度文档
├── evals/                     # 固定评测集与回归阈值
├── src/private_llm_platform/
│   ├── gateway/               # API、逻辑路由、配置、监控
│   ├── knowledge/             # 分块、Embedding、FAISS、重排、RAG、报告
│   └── evaluation/            # 检索/生成评分、回归与失败归因
├── tests/                     # 快速单元与集成测试
├── scripts/                   # 启动、演示、评测和 benchmark 入口
├── artifacts/day1...day15/    # 可追溯的真实结果与最终审计
├── docs/                      # 架构、面试问答与演示讲稿
├── report.md                  # 最终实验报告
├── pyproject.toml
└── uv.lock
```

## 安全、隐私与适用范围

- 示例文档是合成制度，不含真实企业数据；
- RAG Prompt 明确将文档视为待引用数据并忽略其中命令，降低 Prompt Injection 风险；
- 网关使用固定逻辑路由，客户端不能绕过 thinking 策略；
- 错误响应包含稳定错误码、请求 ID 和是否可重试，不回传内部堆栈；
- 当前项目没有实现身份认证、租户隔离、配额、TLS、内容审核或数据加密，不能直接作为
  生产系统上线；
- 私有化部署降低数据离开边界的风险，但不自动等于安全，仍需 IAM、审计、密钥管理、
  网络隔离和漏洞治理。

## 已知限制与后续计划

- 仅在单张 Turing GPU 和 Qwen3-4B 上验证，未覆盖多卡、量化和多副本；
- 评测集只有 40 条合成样本，需要扩展为真实业务分层数据和人工标注集；
- RAG 拒答主要依赖 Prompt，没有独立置信度分类器；
- FAISS 索引为本地静态文件，没有增量更新、权限过滤和版本回滚；
- Prometheus Registry 是单进程模式，流式请求的完整消费时延尚未覆盖；
- 下一步可加入 API Key/RBAC、租户级限流、文档 ACL、持续评测、生产追踪和真实流量
  到达模型。

## 证据索引

- 环境与 vLLM 启动：[`artifacts/day1`](artifacts/day1/README.md)
- 路由、Embedding、Rerank、RAG、报告：`artifacts/day3`～`day7`
- 数据集与检索评测：[`artifacts/day8`](artifacts/day8/README.md)、
  [`artifacts/day9`](artifacts/day9/README.md)
- 生成评测与回归：[`artifacts/day10`](artifacts/day10/README.md)、
  [`artifacts/day11`](artifacts/day11/README.md)
- 监控：[`artifacts/day12`](artifacts/day12/README.md)
- 容量：[`artifacts/day13`](artifacts/day13/README.md)
- 一键演示：`artifacts/day14`
- 干净环境复现与最终审计：[`artifacts/day15`](artifacts/day15/README.md)

完整 15 天实现计划见
[`vllm_serving_lab_project_plan.md`](vllm_serving_lab_project_plan.md)。
