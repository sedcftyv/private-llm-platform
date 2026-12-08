# Day 8：固定回归评测集

## 完成内容

- 新增 40 条带证据标注的 JSONL 评测样本；
- 固定划分为 30 条开发样本和 10 条测试样本；
- 覆盖单文档事实、跨文档综合、精确数值、相似制度区分、无答案拒答和报告生成；
- 每条可回答样本标注相关文档、确定性 `chunk_id`、必要事实和禁止事实；
- 5 条无答案样本要求统一拒答，且不提供伪造的金标准证据；
- 新增严格 Pydantic 数据契约、JSONL 加载器和证据一致性校验器；
- 增加 6 份虚构企业制度，将知识库扩展到 8 份文档、31 个分块；
- 重建本地 FAISS 索引并对新增供应商制度完成真实向量检索验收。

## 数据分布

| 类别 | 数量 |
| --- | ---: |
| 单文档事实 | 14 |
| 精确数值 | 8 |
| 相似制度区分 | 6 |
| 多文档综合 | 4 |
| 无答案拒答 | 5 |
| 结构化报告 | 3 |
| 合计 | 40 |

完整校验摘要见 [`dataset-validation.json`](dataset-validation.json)。

## 真实检索结果

查询“供应商发生安全事件后多久通知公司？”时，新增供应商制度的“安全事件”分块以
`0.7870` 的向量得分位列 Top-1，正确事实为“四小时内通知公司安全团队”。摘要见
[`retrieval-smoke-test.txt`](retrieval-smoke-test.txt)。

## 验证命令

```bash
.venv/bin/python scripts/validate_evaluation_dataset.py
.venv/bin/python scripts/build_knowledge_base.py documents \
  --output data/knowledge_base
.venv/bin/python scripts/search_knowledge_base.py \
  '供应商发生安全事件后多久通知公司？' \
  --index data/knowledge_base \
  --limit 5
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
```

结果：数据集与证据标签校验通过，真实检索命中 Top-1，Ruff 通过，`29 passed`。

## 边界

- 当前 8 份政策用于建立可追溯评测闭环，尚未达到最终验收要求的 20 份文档；
- Day 8 只定义金标准和校验规则，不在本日提前实现 Day 9/10 的指标计算；
- 参考答案用于事实覆盖检查，不采用脆弱的逐字字符串匹配；
- 评测集规模较小，结果用于本项目回归，不代表通用模型能力。
