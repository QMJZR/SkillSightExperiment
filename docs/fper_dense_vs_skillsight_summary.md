# SkillSight FPER 对照结果

日期：2026-12-05
数据：E4 hard-negative 合并集（124 候选、28 FM、17 条 query）
方法：导出 SkillSight top-100，与 Dense 在同一批 (query, skill) 上比较 max(FM) 与 max(valid)

## 1. 结果

| 口径 | n | Dense | SkillSight | SkillSight 95% CI |
|---|---:|---:|---:|---|
| 全部构造候选 | 17 | 3/17 = 17.6% | 2/17 = 11.8% | [3.3%, 34.3%] |
| top-5 实际检索 | 10 | 3/10 = 30.0% | 2/10 = 20.0% | [5.7%, 51.0%] |
| 深层构造负例 | 7 | 0/7 = 0% | 0/7 = 0% | — |

Dense 的数字和此前 E4 记录一致（3/17、3/10、0/7），说明导出和合并没有引入偏差。

## 2. 逐条变化

3 条 Dense 错误在 SkillSight 下的变化：

| query | Dense margin | SkillSight margin | 结果 |
|---|---:|---:|---|
| toolqa_00576 | -0.0011 | **+0.1204** | 被修正 |
| toolqa_01093 | -0.0082 | -0.0653 | 仍错，间隔变大 |
| bigcodebench_00176 | -0.0675 | **-0.2892** | 仍错，间隔明显变大 |

margin 定义：`max(valid) − max(FM)`，负值表示 FM 被排在 valid 前面。

SkillSight 净收益只有 1 条。另外两条不仅没修好，反而错得更稳定。这说明它压低 FPER 不是因为理解了功能是否匹配，而是 lexical fusion 偶然改变了 near-tie 的排序。

## 3. G3 判定

计划里的规则是：Dense FPER ≥ 25%，最强基线 ≥ 15%。

| 口径 | Dense | SkillSight | 判定 |
|---|---|---|---|
| top-5 实际检索 | 30.0% ≥ 25% ✓ | 20.0% ≥ 15% ✓ | 边缘通过 |
| 全部构造候选 | 17.6% < 25% ✗ | 11.8% < 15% ✗ | 不通过 |

两个口径给出相反结论，原因是深层构造负例 0/7：候选越往深处，Dense 和 SkillSight 都分得越开。FM 的排序错误几乎全部集中在 top-5 内部。

## 4. 解释

1. FM 是 **top-rank near-tie 问题**，不是全局表示问题。深层 0/7 在两种方法上一致。
2. SkillSight 的 FPER 下降是**偶然修正**，不是功能校准。证据是它同时让两条错误变得更严重。
3. 可改进空间存在，但只有 1–2 条 query。其中 bigcodebench_00176 在 SkillSight 下 margin 已经到 -0.289，不是靠微调能救的。

## 5. 限制

- n=17（top-5 口径 n=10），CI 极宽。SkillSight top-5 的 95% CI 是 [5.7%, 51.0%]，不能断言它稳定低于 15%。
- 深层构造负例只有 7 条 query，0/7 不能外推为"深层没有 FM"。
- FPER 的分数来自 top-100 导出，不在 top-100 的候选记为 -1。这次涉及 1 条（toolqa_01366 的 FM），对结论无影响。

## 6. 对方法章的影响

- 不支持做一个通用 capability 方法：空间只有 1–2 条，提升上限肉眼可见。
- 支持做一个 **targeted near-tie intervention**：只在 top-5 且 margin 小的 pair 上加功能约束，主表报子集 FPER，辅表报整体不变。
- 如果连这个小干预也做不出来，方法章应降为 Discussion，主线用 failure analysis。

## 7. 复现

```bash
# 导出 SkillSight top-100
PYTHONPATH=/root/skillret venv/bin/python exp/code/pilot/export_skillsight_topk.py \
  --repo-root repo/third_party/SR-Agents-main \
  --cache-dir cache \
  --model-path models/Qwen3-Embedding-0.6B \
  --text-model-cache runs/e0_skillsight/cache \
  --out-dir runs/e0_skillsight/pilot

# 本地算 FPER
python outputs/audit_20261123/fper_calc.py
```
