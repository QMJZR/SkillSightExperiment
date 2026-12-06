# Validation 200 条 FM 估计

日期：2026-12-06
数据：SRA-Bench validation 200 query（144 失败 / 56 成功），Dense top-5
标注：单人工，LLM 预标辅助

## 1. 流程

1. GLM-5.3-Flash + DeepSeek-V4.1-Flash 预标 1,000 对；
2. 高召回规则筛出 144 条 FM 候选（分布在 59 条失败 query + 25 条成功 query）；
3. 人工审计全部 144 条候选；
4. 从 85 条"无候选"的失败 query 里按任务分层抽 21 条，审完整 top-5，估计漏检率。

## 2. 候选集结果（144 条，人工确认）

修正 5 条过宽的 valid 后：

| 指标 | 数量 |
|---|---:|
| invalid | 84 |
| valid | 60 |
| FM pair | 73 |
| 失败 query 有 FM | 35 / 144 = 24.3% |
| 失败 query 的 rank-1 是 FM | 15 / 144 = 10.4% |
| 成功 query 有 FM | 16 / 56 = 28.6% |
| 成功 query 的 rank-1 是 FM | 5 / 56 = 8.9% |

## 3. 漏检抽查（21 条 query，105 对）

| 指标 | 结果 |
|---|---:|
| 抽到的 query 有 FM | 4 / 21 = 19.0% |
| 抽到的 query 有 rank-1 FM | 2 / 21 = 9.5% |

4 条有 FM 的 query：

| query | 任务 | FM 位置 | 说明 |
|---|---|---|---|
| bigcodebench_00072 | bigcodebench | rank 1–5 全是 | 5 个技能都是 csv-data 泛化/CLI 工具，缺完整实现 |
| champ_00131 | champ | rank 1 | Modular Arithmetic，缺指数整除的乘法阶 |
| medcalcbench_00090 | medcalcbench | rank 5 | Target Weight 给的是逆向公式，缺正向 BMI |
| theoremqa_00463 | theoremqa | rank 4 | Trigonometric Limits，缺三角恒等式裂项 |

## 4. 最终估计

把候选集的确认结果和抽查的漏检率合并：

```text
P(FM present | fail) = (35 + 85 × 0.190) / 144 = 51.2 / 144 = 35.5%
  近似 95% CI [28.1%, 43.5%]

P(FM@rank1 | fail)   = (15 + 85 × 0.095) / 144 = 23.1 / 144 = 16.0%
  近似 95% CI [10.9%, 22.8%]
```

CI 用 Wilson 近似，把合并后的估计值当作整数处理，没有做两阶段抽样的精确区间。

## 5. 和 pilot 对比

| 口径 | pilot | validation |
|---|---:|---:|
| FM present | 39/65 = 60.0% | 35.5% |
| FM 主因 / rank1 | 22/65 = 33.8% | 16.0% |

FM present 在 pilot 是 60%，validation 是 35.5%，差异来自样本构成：pilot 的 65 条是失败富集且去掉 FVA 的真失败，validation 的 144 条包含更多 FVA 挽救和跨族案例。

rank1 口径的 33.8% vs 16.0% 差距更大，主要因为 pilot 的 bigcodebench 失败 query 全部有 rank-1 FM（15/15），而 validation 的 bigcodebench 34 条失败里只有 7 条 rank-1 FM。pilot 的 bigcodebench 子样本太小，放大了比例。

**论文里应该报 validation 的 35.5% 和 16.0%，pilot 只作为探索阶段的参考。**

## 6. 限制

- 单人工标注，没有 human–human κ。
- 候选集内部无法和 LLM 比一致性：候选是按"两家都判 invalid"筛的，LLM status 没有变异，κ 必然为 0。
- 漏检抽查只有 21 条 query，19.0% 的漏检率 CI 很宽（约 ±16pp）。
- 4 条抽查 FM 里，medcalcbench_00090 和 theoremqa_00463 的 FM 在 rank 4–5，不影响 top-1，但会影响 top-5 可用性判断。
- toolqa_01411 的 yelp-search 被判为 glue（只差分页和聚合），这条的边界可以再讨论。

## 7. 复现

```bash
python outputs/audit_20261123/check_human_labels.py          # 候选集检查
python outputs/audit_20261123/apply_corrections.py           # 5 条修正
python outputs/audit_20261123/make_uncandidate_sample.py      # 抽样表
python outputs/audit_20261123/check_uncandidate_labels.py     # 抽查检查
python outputs/audit_20261123/validation_fm_estimate.py       # 最终估计
```
