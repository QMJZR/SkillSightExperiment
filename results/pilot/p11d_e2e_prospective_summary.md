# P1-1d：自适应 Top-K（冻结 τ=0.25）与零元数据 `fam_pred_soft` 前瞻性复现（Unseen-200B & Pooled-400）

> **前瞻性复现设计**：`Unseen-200B` 从 `Unseen-4,277` 中排除 `Unseen-200A` 后按任务分层随机抽取 200 条（4 任务 × 50，seed=2027，与 `Val-200`、`Train-1,123`、`Unseen-200A` 严格零交集）。
> **严格冻结参数**：阈值 `τ = 0.25` 沿用前序实验设定且未在 `Unseen-200B` 上做任何调参；Stage 1 全程使用 100% 零元数据双向 OOF `fam_pred_soft`。在 `Unseen-200B` 上共有 `108/200` 条触发 Top-1（其中 `medcalcbench` 触发 `33/50` 条）。

## 1. 严格前瞻性复现：`Unseen-200B`（n=200，50/任务）

| 条件 | 平均 K | 检索 Recall | 检索 Hit | **Agent 准确率** (Δ vs Zero, McNemar) | medcalc | logic | theorem | champ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Zero_Skill` | 0.00 | 0.000 | 0.000 | **61.5%** (-) | 48.0% | 80.0% | 72.0% | 46.0% |
| `Dense_Base` | 3.00 | 0.637 | 0.690 | **71.5%** (+10.0pp (+29/-9, p=0.0017 **)) | 72.0% | 92.0% | 76.0% | 46.0% |
| `Dense_Rerank` | 3.00 | 0.695 | 0.740 | **72.5%** (+11.0pp (+31/-9, p=0.0007 ***)) | 74.0% | 90.0% | 78.0% | 48.0% |
| `Dense_Rerank_Top1` | 1.00 | 0.617 | 0.650 | **74.0%** (+12.5pp (+33/-8, p=0.0001 ***)) | 86.0% | 86.0% | 78.0% | 46.0% |
| `SkillSight_Base` | 3.00 | 0.615 | 0.650 | **72.5%** (+11.0pp (+30/-8, p=0.0005 ***)) | 80.0% | 84.0% | 76.0% | 50.0% |
| `SkillSight_Rerank` | 3.00 | 0.728 | 0.765 | **71.5%** (+10.0pp (+31/-11, p=0.0029 **)) | 74.0% | 86.0% | 76.0% | 50.0% |
| `SkillSight_Rerank_Top1` | 1.00 | 0.600 | 0.630 | **74.5%** (+13.0pp (+34/-8, p=0.0001 ***)) | 84.0% | 88.0% | 76.0% | 50.0% |
| `SkillSight_Rerank_AdaptK` | 1.92 | 0.706 | 0.740 | **74.5%** (+13.0pp (+35/-9, p=0.0001 ***)) | 84.0% | 86.0% | 78.0% | 50.0% |
| `Oracle_Gold` | 1.16 | 0.996 | 1.000 | **76.5%** (+15.0pp (+35/-5, p=0.0000 ***)) | 80.0% | 94.0% | 80.0% | 52.0% |

## 2. 合并大样本汇总：`Pooled-400`（Unseen-200A + Unseen-200B，n=400，100/任务）

| 条件 | 平均 K | 检索 Recall | 检索 Hit | **Agent 准确率** (Δ vs Zero, McNemar) | medcalc | logic | theorem | champ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Zero_Skill` | 0.00 | 0.000 | 0.000 | **62.3%** (-) | 58.0% | 79.0% | 71.0% | 41.0% |
| `Dense_Base` | 3.00 | 0.636 | 0.683 | **68.5%** (+6.2pp (+46/-21, p=0.0031 **)) | 78.0% | 83.0% | 74.0% | 39.0% |
| `Dense_Rerank` | 3.00 | 0.692 | 0.733 | **70.5%** (+8.2pp (+50/-17, p=0.0001 ***)) | 78.0% | 84.0% | 78.0% | 42.0% |
| `Dense_Rerank_Top1` | 1.00 | 0.603 | 0.637 | **71.8%** (+9.5pp (+54/-16, p=0.0000 ***)) | 88.0% | 80.0% | 77.0% | 42.0% |
| `SkillSight_Base` | 3.00 | 0.635 | 0.673 | **71.2%** (+9.0pp (+52/-16, p=0.0000 ***)) | 84.0% | 81.0% | 76.0% | 44.0% |
| `SkillSight_Rerank` | 3.00 | 0.733 | 0.770 | **70.2%** (+8.0pp (+51/-19, p=0.0002 ***)) | 78.0% | 84.0% | 76.0% | 43.0% |
| `SkillSight_Rerank_Top1` | 1.00 | 0.598 | 0.627 | **72.0%** (+9.7pp (+58/-19, p=0.0000 ***)) | 87.0% | 84.0% | 74.0% | 43.0% |
| `SkillSight_Rerank_AdaptK` | 1.90 | 0.706 | 0.740 | **73.2%** (+11.0pp (+60/-16, p=0.0000 ***)) | 87.0% | 85.0% | 77.0% | 44.0% |
| `Oracle_Gold` | 1.16 | 0.998 | 1.000 | **74.5%** (+12.2pp (+61/-12, p=0.0000 ***)) | 84.0% | 89.0% | 81.0% | 44.0% |

## 3. 关键配对精确 McNemar 检验（Prospective-200B & Pooled-400）

| 评测集 | 条件 A | 条件 B | Acc A | Acc B | ΔAcc | 胜/负 | McNemar p (sig) |
|---|---|---|---:|---:|---:|---|---|
| Prospective_200B | `Oracle_Gold` | `Zero_Skill` | 76.5% | 61.5% | **+15.0pp** | +35/-5 | 0.0000 (***) |
| Prospective_200B | `Dense_Rerank` | `Zero_Skill` | 72.5% | 61.5% | **+11.0pp** | +31/-9 | 0.0007 (***) |
| Prospective_200B | `Dense_Rerank` | `Dense_Base` | 72.5% | 71.5% | **+1.0pp** | +10/-8 | 0.8145 (ns) |
| Prospective_200B | `Dense_Rerank_Top1` | `Zero_Skill` | 74.0% | 61.5% | **+12.5pp** | +33/-8 | 0.0001 (***) |
| Prospective_200B | `SkillSight_Rerank` | `Zero_Skill` | 71.5% | 61.5% | **+10.0pp** | +31/-11 | 0.0029 (**) |
| Prospective_200B | `SkillSight_Rerank_AdaptK` | `Zero_Skill` | 74.5% | 61.5% | **+13.0pp** | +35/-9 | 0.0001 (***) |
| Prospective_200B | `SkillSight_Rerank_AdaptK` | `SkillSight_Rerank` | 74.5% | 71.5% | **+3.0pp** | +8/-2 | 0.1094 (ns) |
| Prospective_200B | `SkillSight_Rerank_Top1` | `SkillSight_Rerank` | 74.5% | 71.5% | **+3.0pp** | +13/-7 | 0.2632 (ns) |
| Prospective_200B | `Oracle_Gold` | `SkillSight_Rerank_AdaptK` | 76.5% | 74.5% | **+2.0pp** | +9/-5 | 0.4240 (ns) |
| Pooled_400 | `Oracle_Gold` | `Zero_Skill` | 74.5% | 62.3% | **+12.2pp** | +61/-12 | 0.0000 (***) |
| Pooled_400 | `Dense_Rerank` | `Zero_Skill` | 70.5% | 62.3% | **+8.2pp** | +50/-17 | 0.0001 (***) |
| Pooled_400 | `Dense_Rerank` | `Dense_Base` | 70.5% | 68.5% | **+2.0pp** | +24/-16 | 0.2682 (ns) |
| Pooled_400 | `Dense_Rerank_Top1` | `Zero_Skill` | 71.8% | 62.3% | **+9.5pp** | +54/-16 | 0.0000 (***) |
| Pooled_400 | `SkillSight_Rerank` | `Zero_Skill` | 70.2% | 62.3% | **+8.0pp** | +51/-19 | 0.0002 (***) |
| Pooled_400 | `SkillSight_Rerank_AdaptK` | `Zero_Skill` | 73.2% | 62.3% | **+11.0pp** | +60/-16 | 0.0000 (***) |
| Pooled_400 | `SkillSight_Rerank_AdaptK` | `SkillSight_Rerank` | 73.2% | 70.2% | **+3.0pp** | +17/-5 | 0.0169 (*) |
| Pooled_400 | `SkillSight_Rerank_Top1` | `SkillSight_Rerank` | 72.0% | 70.2% | **+1.7pp** | +23/-16 | 0.3368 (ns) |
| Pooled_400 | `Oracle_Gold` | `SkillSight_Rerank_AdaptK` | 74.5% | 73.2% | **+1.2pp** | +17/-12 | 0.4583 (ns) |