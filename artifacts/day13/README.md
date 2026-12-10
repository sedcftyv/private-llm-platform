# Day 13：vLLM 容量规划与成本优化

## 实验结论

- 2400/2400 个正式请求成功，没有 OOM 或服务错误；
- O0 并发扫描的 1、4、8、16、32 均满足成功率 100%、P95 TTFT ≤ 2000 ms、
  P95 TPOT ≤ 100 ms；
- 已测试范围内推荐最大并发为 32，此结论不是 2080 Ti 的绝对并发上限；
- O0 并发 32 平均达到 3.652 请求/s、467.459 输出 Token/s，合并 P95 TTFT
  为 774.540 ms、P95 TPOT 为 61.704 ms；
- 相同并发 8 下，O2 相对 O0 的请求吞吐降低 15.15%，P95 TTFT 增加
  335.41%，因此当前 vLLM 版本与 Turing GPU 组合推荐 O0；
- 512 Token 共享前缀场景中，开启 Prefix Cache 后请求吞吐提升 46.81%，
  P95 TTFT 降低 28.85%，并使该负载从 SLO FAIL 变为 PASS。

以上结论只适用于本次 Qwen3-4B、FP16、4096 最大上下文、单张 22 GB RTX
2080 Ti 和当前软件版本。不能直接外推到其他模型、长度、GPU 或线上到达分布。

## 实验设计

| 变量 | 配置 |
| --- | --- |
| 常规 RAG 负载 | 512 输入 Token、128 输出 Token |
| 共享前缀负载 | 512 固定前缀 + 512 随机 Token、128 输出 Token |
| 到达方式 | `request-rate=inf`，由 `max-concurrency` 限流 |
| 并发扫描 | 1、4、8、16、32 |
| 优化对照 | O0 与 O2，并发 8 |
| Prefix Cache 对照 | enabled 与 disabled，并发 8 |
| 重复次数 | 每个配置 3 次，每次 100 请求 |
| 采样 | `temperature=0`、`ignore-eos`、固定 seed 13 |
| 预热 | 每次正式测试前 5 个请求 |
| SLO | 成功率 100%、P95 TTFT ≤ 2000 ms、P95 TPOT ≤ 100 ms |

三组服务配置之间均重启 vLLM，隔离 O0/O2 与 Prefix Cache 开关。每次运行保存逐请求
TTFT、latency、输入/输出 Token 和错误，最终将同配置 300 个请求合并计算分位数；
吞吐使用三次运行的算术平均。

## 并发扫描

| 并发 | 请求/s | 输出 Token/s | P95 TTFT(ms) | P95 TPOT(ms) | SLO |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.413 | 52.810 | 148.677 | 23.709 | PASS |
| 4 | 1.373 | 175.712 | 139.384 | 24.291 | PASS |
| 8 | 2.264 | 289.775 | 235.723 | 28.646 | PASS |
| 16 | 3.318 | 424.665 | 405.285 | 34.907 | PASS |
| 32 | 3.652 | 467.459 | 774.540 | 61.704 | PASS |

从并发 16 提高到 32 时，请求吞吐只增加约 10%，P95 TPOT 却从约 35 ms 增加到
约 62 ms，表明吞吐收益开始递减。对更严格的交互延迟目标，应选并发 16；在本项目
声明的 SLO 下可以选择并发 32。

## O0/O2 与 Prefix Cache

| 对照 | 基线 | 候选 | 吞吐变化 | P95 TTFT 变化 | P95 TPOT 变化 |
| --- | --- | --- | ---: | ---: | ---: |
| 优化级别 | O0 | O2 | -15.15% | +335.41% | +8.09% |
| 共享前缀缓存 | disabled | enabled | +46.81% | -28.85% | -25.41% |

常规 RAG 服务中，O2 健康就绪耗时为 30.363 秒，O0 为 21.044 秒。O2 的编译优化
没有在本次 Turing 环境中转化为收益，因此不能把“更高优化级别”直接等同于“更快”。

Prefix Cache 第一轮保留了缓存从冷到热的实际过渡，后两轮为稳定热缓存。即使合并
冷启动请求，缓存仍带来明显收益；该策略适合企业统一 System Prompt 或固定模板，
对没有共享前缀的请求不会产生同等收益。

## GPU 资源

| 服务配置 | 峰值显存(MiB) | 峰值温度(°C) | 峰值功耗(W) | 峰值利用率 |
| --- | ---: | ---: | ---: | ---: |
| 共享前缀 / O0 / Prefix disabled | 18353 | 67 | 261.47 | 100% |
| 共享前缀 / O0 / Prefix enabled | 18421 | 66 | 247.06 | 100% |
| 常规 RAG / O0 / Prefix enabled | 18396 | 71 | 290.15 | 100% |
| 常规 RAG / O2 / Prefix enabled | 18388 | 68 | 284.50 | 100% |

## 复现

运行完整 24 样本矩阵：

```bash
.venv/bin/python scripts/run_day13_benchmarks.py
```

重新汇总原始结果并应用 SLO：

```bash
.venv/bin/python scripts/summarize_day13_benchmarks.py
```

可通过 `--num-prompts` 和 `--repetitions` 缩小试跑规模，但少量样本不能作为正式
P95 结论。启动脚本支持 `OPTIMIZATION_LEVEL=0|2` 和
`PREFIX_CACHING=enabled|disabled`。

## 产物

- [`benchmark-report.md`](benchmark-report.md)：便于阅读的自动汇总报告；
- [`summary.json`](summary.json)：机器可读汇总、对照变化率和 GPU 峰值；
- [`manifest.json`](manifest.json)：24 次运行状态、耗时和服务启动时间；
- [`raw/`](raw/)：vLLM 保存的 24 份逐请求详细 JSON；
- `telemetry/`：每秒一次的 GPU 显存、温度、功耗、频率和利用率；
- `logs/`：本地服务日志，因体积和机器相关性不提交 Git。

简历或面试中引用数字时，应同时说明硬件、模型、输入/输出长度、并发、SLO 和重复
次数，不把本实验结果包装成生产环境的普遍性能。
