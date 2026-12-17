# 实验总览（2026-12-05）

按时间顺序记录每个实验的问题、结果和结论。所有数字都可在 `results/` 复现。

| # | 实验 | 问题 | 关键结果 | 结论 | 文档 |
|---|---|---|---|---:|---|
| 1 | 基线复现 | 能否在 V100 复现 SRA-Bench | Dense 66.00 / SkillSight 86.09 | 可复现，差 0.04pp | server_v100_setup.md |
| 2 | Gold 审计 | gold 是否都有效 | 26/33 = 78.8% | 21% 的 gold 缺核心能力 | pilot500_audit_summary.md |
| 3 | FVA 审计 | 单 gold 是否低估检索 | 16/16 成立 | 有效替代被漏算 | pilot500_audit_summary.md |
| 4 | FM 审计 | 失败主因是什么 | present 60%，保守主因 33.8% | FM 存在，但需分层 | pilot500_fm_audit_summary.md |
| 5 | FPER 对照 | SkillSight 能否分开 FM | Dense 17.6%，SkillSight 11.8% | 只救 1 条，非功能校准 | fper_dense_vs_skillsight_summary.md |
| 6 | FM 类型学 | FM 由什么构成 | 6 类，API 30.7% / 步骤 26.7% | 任务决定类型 | fm_taxonomy_summary.md |
| 7 | 约束重排 | 显式约束能否救 FM | 17 条 3→2，p≈0.88 | 方向对，样本不足 | constraint_rescore_summary.md |
| 8 | 可执行性过滤 | 泛化技能能否过滤 | bigcodebench +5.16pp | 有效，但被 #10 覆盖 | exec_filter_summary.md |
| 9 | 任务族先验 | 领域不匹配占多少 | Dense +14.85pp | stage 1 是最大失败来源 | family_prior_summary.md |
| 10 | 失败分层 | 三层各占多少 | fail@10 27.1% → 14.7% | stage 1 占 45.8%，stage 2 零增量 | failure_stage_summary.md |
| 11 | API 覆盖度 | 模块匹配能否识别 API 缺失 | gold 0.50 vs FM 0.32 | 区分度不足，负结果 | api_coverage_summary.md |
| 12 | Validation FM | 失败里 FM 占多少 | present 35.5%，rank1 16.0% | 正式估计，支持失败分层 | validation_fm_summary.md |

## 一句话结论

SRA-Bench 上的检索失败接近一半来自领域不匹配，一个结构性的族先验就能拿到 +14.85pp。剩下 14.7% 才是功能不匹配（FM）的真实空间，而现有结构信号（可执行性、API 覆盖度、约束词）在这部分基本无效，需要能力级表示。

## 失败分层

```text
27.1% fail@10
├── 12.4pp  领域不匹配        族先验可解
└── 14.7pp  功能不匹配        FM 的真实空间
    ├── API 缺失 23 条        规则无效（#11）
    ├── 步骤/公式缺失 20 条
    ├── 数据源错配 10 条
    └── 泛化说明 10 条        可执行性信号可解，但被族先验覆盖
```

## 还没做的

- validation 200 条的人工 FM 标注（目前只有 pilot 500 对）；
- human–human κ；
- SkillSight + 族先验的逐层组合验证；
- stage 2 的能力级方法（LLM 抽 API、AST 匹配、执行验证）。
