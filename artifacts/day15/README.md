# Day 15：最终复现与面试准备

Day 15 的目标是从独立环境验证仓库，并将系统设计、RAG、评测监控和 vLLM 性能取舍
整理成可在 8～10 分钟内讲清楚的材料。

## 交付物

- `scripts/verify_clean_reproduction.sh`：在 `/tmp` 创建源码快照和全新 Python 3.12
  虚拟环境，按 `uv.lock` 安装后运行 lint、测试和证据审计；
- `scripts/audit_project.py`：自动检查 Day 1～14 证据、数据集规模、质量与性能数字、
  回归门禁和文档可追溯性；
- `docs/interview_guide.md`：项目介绍与常见面试问题；
- `docs/demo_script.md`：8～10 分钟演示讲稿。

## 2026-12-11 实际结果

独立复现使用 Python `3.12.16`，从锁文件安装 59 个包；未复用项目 `.venv`：

- Ruff：通过；
- pytest：`42 passed in 0.96s`；
- 最终证据审计：`28/28 PASS`；
- 复现脚本退出码：`0`。

完整终端输出保存在 `clean-reproduction.txt`，审计逐项结果保存在
`final-audit.json`。`uv` 的 hardlink 警告表示缓存与临时目录位于不同文件系统，已自动
退回文件复制，不影响安装或验证结果。

## 验收边界

该复现验证锁定依赖、代码检查、CPU 快速测试和已保存证据的一致性，不会重新下载模型、
启动 Qwen3-4B 或重复约数小时的 GPU benchmark。GPU 运行证据分别保存在 Day 1、
Day 10、Day 13 和 Day 14；若硬件、模型或 vLLM 版本变化，应重新执行对应实验，而不是
沿用本次数字。
