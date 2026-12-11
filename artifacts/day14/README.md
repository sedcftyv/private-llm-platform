# Day 14：可复现项目仓库与一键演示

## 完成内容

- 将按天追加的 README 重构为面向招聘方和工程复现的项目文档；
- 新增 Mermaid 总体架构图、RAG 时序图、离线质量闭环和信任边界；
- 新增最终实验报告，统一汇总检索、生成、归因、监控和容量结果；
- 启动脚本支持环境变量，不再要求修改硬编码路径；
- 新增 `.env.example`，说明 vLLM、模型、BGE 和知识库配置；
- 新增一键演示脚本，负责索引、进程生命周期、就绪检查、验收和清理；
- 本地 HTTP 检查和演示客户端显式绕过代理，避免 localhost 请求被代理劫持；
- 可选复用已存在的健康服务，但默认拒绝接管未知进程。

## 真实演示结果

2026-12-11 17:36（Asia/Shanghai）运行 `./scripts/run_demo.sh`，7/7 步骤通过：

| 步骤 | 结果 | 实测摘要 |
| --- | --- | --- |
| 服务与注册表 | PASS | 4 个逻辑/专用模型均可见 |
| fast 路由 | PASS | thinking=false，609.17 ms |
| reasoning 路由 | PASS | thinking=true，正确返回 323，8613.16 ms |
| 带引用 RAG | PASS | Top-1 为“住宿费超标处理”，回答引用 `[1]` |
| 无答案拒答 | PASS | 明确回答“根据当前资料无法确定” |
| Prometheus | PASS | 验证请求、延迟、路由、检索和重排指标 |
| 回归与容量证据 | PASS | 基线 PASS；Recall@5=0.5 模拟退化被门禁判为 FAIL；推荐并发 32 |

完整机器可读结果见 [`demo-output.json`](demo-output.json)。演示输出保留答案和引用元数据
用于作品验证；生产日志仍不记录问题、答案或证据正文。

## 使用方法

空闲端口下运行：

```bash
./scripts/run_demo.sh
```

加入结构化报告场景：

```bash
./scripts/run_demo.sh --include-report
```

确认已有服务属于当前项目且健康时，可以显式复用：

```bash
DEMO_REUSE_SERVICES=1 ./scripts/run_demo.sh
```

默认行为是 fail-closed：发现健康服务占用端口时不会接管；发现端口存在非健康 HTTP
服务时也不会终止未知进程。脚本只清理由自己启动的进程组。

## 验证命令

```bash
uv lock --check
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
bash -n scripts/run_demo.sh scripts/start_gateway.sh scripts/start_vllm_o0.sh
./scripts/run_demo.sh
```

本次静态和快速测试结果为 42 passed。真实演示退出后 8000/8080 端口均无监听，证明
清理逻辑生效。
