# Constraint-aware rescoring 原型结果

日期：2026-12-05
范围：E4 17 条同时含 FM 与 valid 的 query
代码：`outputs/audit_20261123/constraint_prototype.py`

## 1. 方法

从 query 抽三类通用约束，不针对具体 query 写规则：

| 类型 | 抽取 | 匹配 |
|---|---|---|
| 命名方法 | `using the X formula/method/rule`、`X's rule` | skill 全文含该方法名 |
| 查询粒度 | `from A to B`、`between X and Y`、`date range` | 只看 name + description：含 multi-day/range 记 +1，含 single-day 记 -1 |
| 实体/数据集 | 混合大小写的专名（aNMM、TrecQA） | skill 全文含该实体记 +1，否则 0 |

打分：`s_final = s_dense + λ · mean(constraint_score)`，λ=0.08，只在 top-5 内重排。

关键设计：range 判断只看标题和描述。正文里常出现 "range" 这类概念词，看正文会误判。第一版就是因为看了正文，FM 和 valid 同时命中，没有区分度。

## 2. 结果

| 口径 | Dense | +constraint |
|---|---:|---:|
| 全部 17 条 | 3/17 = 17.6% | **2/17 = 11.8%** |
| top-5 的 10 条 | 3/10 = 30.0% | **2/10 = 20.0%** |

只有 1 条被修正：

| query | 约束 | Dense margin | 调整后 margin |
|---|---|---:|---:|
| toolqa_00576 | range: multi-day | -0.0011 | **+0.1589** |

另外 2 条没有变化：

| query | 原因 |
|---|---|
| bigcodebench_00176 | 缺 `socket.gethostbyaddr`，是核心 API 差异，不是自然语言约束 |
| toolqa_01093 | 需要 aNMM/TrecQA 的具体表格数据，valid 技能也不提这两个词，实体规则无法区分 |

## 3. 随机基线

17 条里 3 条错误，假设随机扰动让每条错误有 50% 概率翻转：

```text
P(剩下 2 条错误) = 0.378
P(剩下 ≤2 条错误) = 0.877
```

也就是说，"救回 1 条"在 n=17 上几乎必然出现，**p ≈ 0.88，完全不显著**。

这不是方法无效，是样本量不足以区分方法和随机扰动。

## 4. 和 SkillSight 的对比

两者救的是同一条 toolqa_00576，也都没救另外两条。区别是 SkillSight 让 bigcodebench_00176 的 margin 从 -0.0675 恶化到 -0.2892，而约束规则不动它（因为该 query 没有可抽的约束）。

## 5. 结论

1. 方向可行：range 这类显式约束确实能把 near-tie 翻过来，且改动可解释。
2. 覆盖太窄：17 条里只有 3 条能抽到约束，其中 1 条有区分度。
3. 评估集不足：n=17 无法做任何统计断言，必须扩到 50 条以上有 FM+valid 的 query。

## 6. 下一步

1. 把规则应用到 pilot 500 对，统计约束命中率和排序变化率，确认干预是稀疏的、安全的。
2. 在 validation 200 条里找更多 FM+valid 的 query，把 FPER 的评估集从 17 扩到 50+。
3. 扩完之后再决定方法章是写成 targeted intervention 还是 Discussion。

## 7. 复现

```bash
python outputs/audit_20261123/constraint_prototype.py
# 读 corpus.json.zip，输出 constraint_rescore_prototype.csv
```
