# 系统架构与边界

## 设计原则

系统将生成模型视为一个受治理的后端，而不是业务直接调用的最终产品。网关负责稳定
接口和能力策略；知识链路负责提供证据；评测与监控分别回答“版本是否可发布”和
“线上是否健康”；benchmark 回答“当前硬件可以承载多少负载”。

## 在线链路

```mermaid
sequenceDiagram
    participant C as 业务客户端
    participant G as FastAPI 网关
    participant E as BGE Embedding
    participant F as FAISS
    participant R as BGE Reranker
    participant V as vLLM / Qwen3-4B

    C->>G: POST /v1/knowledge/chat
    G->>E: 编码问题（CPU）
    E-->>G: Query Vector
    G->>F: Top-20 向量召回
    F-->>G: 候选分块与检索分数
    G->>R: 问题—候选对精排（CPU）
    R-->>G: Top-5 与重排分数
    G->>V: 编号证据 Prompt，qwen3-fast
    V-->>G: 答案与 Token 用量
    G-->>C: 答案、引用、排名轨迹、分阶段延迟
```

普通 Chat 不经过知识链路，由逻辑注册表将 `qwen3-fast` 或 `qwen3-reasoning` 映射
到同一个上游 Qwen3-4B，并在服务端强制 thinking 开关。结构化报告使用指定文档范围、
JSON Mode、Pydantic Schema 和最多一次修复重试。

## 离线质量闭环

```mermaid
flowchart LR
    Data[版本化评测集] --> Retrieval[Recall@K / MRR / NDCG]
    Data --> Generation[事实 / 禁止事实 / 引用 / 拒答 / Schema]
    Retrieval --> Attribution[失败归因]
    Generation --> Attribution
    Attribution --> Gate[版本化阈值门禁]
    Gate -->|PASS| Release[允许发布]
    Gate -->|FAIL| Fix[修改检索、Prompt、模型或配置]
    Fix --> Retrieval
```

检索评测不调用生成模型，因此可以快速定位召回或重排问题。生成响应保存在 JSONL，
评分规则变化时可离线重算。失败归因采用确定性优先级，避免同一问题被随意归类。

## 运行观测与容量

FastAPI 中间件为请求生成或透传有长度限制的请求 ID，记录低基数字段并更新独立
Prometheus Registry。日志与指标不记录 Prompt、答案和文档正文。容量测试绕过业务
网关直接访问 vLLM，避免将 CPU 检索/重排耗时误算为生成引擎性能。

Day 13 分别隔离以下服务组：

- O0 + Prefix Cache，常规 RAG 长度，并发 1/4/8/16/32；
- O2 + Prefix Cache，常规长度，并发 8；
- O0 + Prefix Cache enabled/disabled，共享前缀长度，并发 8。

每组保留原始逐请求 JSON、服务启动时间和每秒 GPU 遥测。

## 信任边界

| 边界 | 当前控制 | 仍需生产补充 |
| --- | --- | --- |
| 客户端 → 网关 | Schema、逻辑模型白名单、稳定错误 | 认证、RBAC、限流、TLS |
| 网关 → vLLM | 仅内网地址、服务端路由策略、超时 | mTLS、熔断、多副本发现 |
| 文档 → Prompt | 编号证据、忽略文档命令的系统提示 | 文档 ACL、内容扫描、租户隔离 |
| 日志与指标 | 不记录正文、固定标签集合 | 集中审计、保留策略、访问控制 |
| 模型与依赖 | 固定环境快照、离线回归 | 镜像签名、SBOM、漏洞扫描 |

## 部署边界

当前实现是单机、单进程网关和单 GPU 生成后端。Embedding/Reranker 固定在 CPU，
以保护生成显存。FAISS 是本地静态索引；Prometheus 指标不是 multiprocess 模式。
这些选择适合展示完整工程闭环，但不能直接替代生产高可用架构。
