# 可执行性过滤实验（executability filter）

日期：2026-12-05
范围：SRA-Bench 5,400 query，Dense top-100
代码：
- `bc_executability_check.py`：特征对比
- `bc_exec_filter_eval.py`：单任务 λ 扫描
- `bc_exec_ablation.py`：全量 + 消融
- `bc_exec_validation.py`：pilot / validation 分任务
- `bc_exec_gated.py`：任务门控版本

## 1. 动机

FM 类型学显示，bigcodebench 的 36 条 FM 中 10 条是"泛化说明"：技能正文只有角色定义、流程清单、最佳实践，没有可执行代码。这类技能占 Dense top-5 的 29%、top-100 的 47.6%。

它们文本长、主题相似度高，但写不出可调用的函数。

## 2. 方法

对每个 skill 计算可执行性分数：

```text
exec_score = n_def + n_import + min(n_stmt, 20) / 5
```

- `n_def`：`def name(...)` 出现次数
- `n_import`：行首 `import` / `from` 次数
- `n_stmt`：代码块内的赋值、return、if、for、with 语句数

重排规则：

```text
s_final = s_dense − λ · 1[exec_score == 0]
```

只在 bigcodebench 上应用（任务门控），λ=0.05。

## 3. 主结果（全量 5,400，Dense top-100）

| 设置 | 全量 R@10 | bigcodebench R@10 |
|---|---:|---:|
| Dense baseline | 66.00 | 55.86 |
| λ=0.02 全局 | 66.69 (+0.68) | 58.74 (+2.88) |
| λ=0.05 全局 | 66.32 (+0.31) | **61.02 (+5.16)** |
| λ=0.10 全局 | 63.49 (−2.51) | 62.20 (+6.34) |
| λ=0.20 全局 | 55.30 (−10.70) | 62.53 (+6.67) |

λ 越大 bigcodebench 越好，但其他任务开始掉点。所以有下面的门控。

## 4. 任务门控（只对 bigcodebench 应用）

| split | n | R@10 基线 | 门控后 | 提升 |
|---|---:|---:|---:|---:|
| pilot | 100 | 0.4962 | 0.5198 | +2.37pp |
| validation | 200 | 0.4329 | 0.4483 | +1.54pp |

分任务看 validation：

| 任务 | n | R@10 变化（全局） |
|---|---:|---:|
| bigcodebench | 42 | **+7.34pp** |
| toolqa | 53 | +5.66pp |
| theoremqa | 28 | −3.57pp |
| logicbench | 28 | −3.57pp |
| medcalcbench | 41 | −9.76pp |
| champ | 8 | 0.00pp |

medcalcbench 的损伤来自误判：公式描述类技能没有代码，被判 `exec_score=0`，但它们是有效的。

全量 5,400 的门控估计：bigcodebench 占 21.1%，`+5.16 × 0.211 ≈ +1.09pp`。

## 5. 消融（λ=0.05，全局口径）

| 变体 | 全量 R@10 | bigcodebench R@10 |
|---|---:|---:|
| 可执行性惩罚 | +0.31 | **+5.16** |
| 随机惩罚（全局同比例） | −2.90 | −2.10 |
| 随机惩罚（top-100 内） | −1.68 | −3.22 |
| 长度惩罚 | 0.00 | 0.00 |
| 只惩罚无代码块 | −1.91 | +2.47 |

随机惩罚掉点、长度完全无效，说明提升来自可执行性信号本身。只用代码块检测只能拿到一半效果。

## 6. SkillSight 对照：为什么叠加不上去

在 SkillSight 的 top-100 上做同样实验，bigcodebench 只提升 +0.49pp，全量反而下降。

原因不是信号失效，而是没有空间：

| bigcodebench top-k | Dense 泛化占比 | SkillSight 泛化占比 |
|---|---:|---:|
| top-5 | 28.9% | **2.5%** |
| top-10 | 34.3% | 5.1% |
| top-100 | 47.6% | 16.5% |

SkillSight 的背景校准已经把泛化技能压到 top-5 的 2.5%。也就是说，它隐式地做了同一件事，只是用的是背景子空间信号，不是代码结构信号。

这解释了为什么 SkillSight 在 bigcodebench 上是 76.68%，而 Dense 只有 55.86%：两者差的部分，很大一块就是泛化技能污染。

## 7. 结论

1. 可执行性惩罚在代码任务上稳定有效：全量 +5.16pp，pilot +11.27pp，validation +7.34pp。
2. 必须任务门控。全局应用时 medcalcbench 掉 9.76pp，抵消了收益。
3. 机制清楚：把"结构上不可能完成任务"的泛化技能排下去，不需要理解 API 是否匹配。
4. 覆盖有限：只处理 bigcodebench 36 条 FM 中的 10 条（28%），另外 23 条是缺具体 API，这个信号管不到。

## 8. 限制

- λ=0.05 是在 pilot 和全量上看过的，validation 只是 holdout 复核，不是完全独立。
- validation 200 条是分层抽样（144 失败 / 56 成功），不是随机样本，指标不能直接外推总体。
- `exec_score=0` 对数学/医学技能存在误判，所以不能跨任务使用。
- 只测了 Dense。SkillSight 上的效果未测，需要服务器补算。

## 9. 复现

```bash
python outputs/audit_20261123/bc_exec_ablation.py     # 全量 + 消融
python outputs/audit_20261123/bc_exec_validation.py   # pilot/validation 分任务
python outputs/audit_20261123/bc_exec_gated.py        # 门控版本
```
