# 任务族先验实验

日期：2026-12-05
范围：SRA-Bench 5,400 query，Dense / SkillSight top-100
代码：
- `family_diagnose.py`：gold 与候选的族分布
- `family_prior_eval.py`：真实族先验（上界）
- `family_classifier.py`：文本分类器恢复任务族
- `family_prior_predicted.py`：用预测族替代 ID 前缀
- `family_prior_ablation.py`：消融

## 1. 诊断

corpus 的族分布极度不平衡：

| 族 | 技能数 | 占比 |
|---|---:|---:|
| web | 25,626 | 97.6% |
| theoremqa | 320 | 1.2% |
| bigcodebench | 139 | 0.5% |
| champ | 89 | 0.3% |
| medcalcbench | 55 | 0.2% |
| logicbench | 19 | 0.07% |
| toolqa | 14 | 0.05% |

**所有 gold 都是 100% 同族。** 六个任务、7,570 个 gold 标注，没有一条 gold 来自 `web_`。

Dense top-5 的同族比例：

| 任务 | top-5 同族 |
|---|---:|
| medcalcbench | 96.1% |
| champ | 80.0% |
| theoremqa | 67.9% |
| bigcodebench | 35.2% |
| logicbench | 25.3% |
| toolqa | 16.9% |

toolqa 和 logicbench 的 top-5 里，80% 以上是 web 技能。

## 2. 真实族先验（上界）

惩罚跨族候选，λ=0.2 即饱和：

| 方法 | baseline R@10 | 加族先验 | 变化 |
|---|---:|---:|---:|
| Dense | 0.6600 | 0.8119 | +15.18pp |
| SkillSight | 0.8609 | 0.9028 | +4.19pp（λ=1.0） |

Dense 分任务：bigcodebench 0.559→0.809，toolqa 0.502→0.745，logicbench 0.353→0.546。

## 3. 用文本分类器替代 ID 前缀

TF-IDF（40k 特征，1-2 gram）+ 逻辑回归，80/20 划分：

```text
accuracy 99.8%，macro F1 0.966
非 web 类中 97.7% 预测正确
没有一个非 web 技能被误判为 web
```

技能文本里几乎不出现任务名（bigcodebench 0.7%，其他族接近 0），所以不是名称泄漏，是真实的领域词汇。

用预测族做先验：

| 方法 | 真实族 | 预测族 | 差距 |
|---|---:|---:|---:|
| Dense | +15.18pp | +14.85pp | 0.33pp |
| SkillSight | +2.51pp | +2.32pp | 0.19pp |

**元数据换成可推断信号，效果几乎不损失。**

## 4. 消融

λ=0.5，Dense：

| 变体 | 全量 | bigcodebench |
|---|---:|---:|
| 预测族先验 | +14.85 | +24.24 |
| 随机族标签 | −0.19 | −0.35 |
| **只惩罚预测为 web 的技能** | **+14.48** | **+23.94** |
| 只在 bigcodebench 上应用 | +5.12 | +24.24 |
| 族先验 + exec filter | +12.26 | +24.24 |

两个关键点：

1. **只惩罚 web 就拿到 97.6% 的收益**。不需要七类分类器，只需要判断"是不是通用技能"。
2. **族先验之后 exec filter 没有额外收益**。bigcodebench 已经到 0.801，泛化技能的问题被 web 惩罚覆盖了。

## 5. 解读：SRA-Bench 的领域偏差

这个结果说明，SRA-Bench 的检索失败有很大一部分不是"功能不匹配"，而是"领域不匹配"：

- 97.6% 的候选是通用 web 技能；
- gold 从不来自 web；
- 所以只要把 web 技能排后，R@10 就能从 66 到 81。

这意味着 SRA-Bench 上的"检索难度"有相当一块来自领域先验，而不是功能理解。

对 FM 研究的影响：
- FM 的定义是"主题相关但功能不对"，前提是**主题已经匹配**；
- 但在 SRA-Bench 上，很多失败连领域都没匹配，属于 FM 之前的阶段；
- 所以 FM 的"剩余空间"比 pilot 的 33.8% 看起来更小。

## 6. FVA 代价

pilot 有 16 条人工确认的 FVA（非 gold 但完全可用）。加上族先验后：

| 指标 | baseline | 加族先验 | 变化 |
|---|---:|---:|---:|
| FVA@5 | 100% | 87.5% | −12.5pp |
| FVA@10 | 100% | 87.5% | −12.5pp |
| FVA@100 | 100% | 100% | 0 |

只有 2 条受影响，都是**跨族** FVA：

| pair | query 任务 | FVA 技能族 | baseline rank | adjusted rank |
|---|---|---|---:|---:|
| Q034B | theoremqa | champ | 2 | 28 |
| Q041E | champ | theoremqa | 3 | 46 |

`web_` 的 FVA（Q039B、Q049B，都是 `web_07614`）排名不变，因为它们的分数比同 query 的其他 web 候选高，0.5 的惩罚不足以把它们推后。

代价是 12.5% 的 FVA 可发现性，换来 14.85pp 的 gold R@10。这个 trade-off 必须在论文里明写。

## 7. 限制

- 惩罚 web 会伤害 FVA：pilot 里 16 条 FVA 全部是 web 技能。R@10 只算 gold，所以看不出这个损失。论文必须同时报 FVA 可发现性。
- 这个信号在 SRA-Bench 上特别强，因为技能库按任务族构造。真实场景中通用技能可能是有效的，不能直接照搬。
- 分类器 99.8% 的准确率是 SRA-Bench 的特性，其他数据集不一定。
- 只测了 top-100 重排，没有测端到端。

## 8. 对论文定位的影响

原计划是"FM 是主要失败模式，需要功能感知的方法"。这个实验说明：

1. 在 SRA-Bench 上，最大的失败来源是领域不匹配，不是功能不匹配；
2. FM 是领域匹配之后的第二层问题，空间更小；
3. 一个领域先验就能拿到 +15pp，比任何功能方法都强。

这不一定否定 FM 的价值，但论文必须先把"领域不匹配"和"功能不匹配"分开报告，否则 FM 的占比会被高估。

建议在论文里加一节：**failure stage decomposition**

```text
stage 1  领域不匹配（跨族）
stage 2  领域匹配但功能不匹配（FM）
stage 3  功能匹配但排序不对
```

现在的证据支持：stage 1 占大头，stage 2 是 33.8% 的保守估计，stage 3 是 near-tie。
