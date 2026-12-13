# P8-B3：ToolRet 外部基准 100% 零元数据 `fam_pred_soft` 统一评测与同域零 Gold 蒸馏对比报告

> **统一口径**：Stage 1 与 Stage 2 全程使用 100% 零任务元数据的双向 5-fold OOF `fam_pred_soft`（Query 分类 Acc `93.05%`），且 Top-20 CE 缓存经 V100 补算达到 **100.00% 真实推理覆盖**。
> **同域零 Gold 蒸馏验证**：按子任务分层 50/50 划分 `ToolRet-Train-625`（全程不使用任何 Gold 工具标签，仅用无监督 Qwen3 + O(1) 画像 + 词法软目标蒸馏 3 轮，耗时 `359.8s`）与严格未见 `ToolRet-Unseen-627`（推理延迟 `56.3 ms/query`，0 次 LLM 调用），直接检验**文档形态边界（SRA 长篇程序性 Markdown 技能 vs ToolRet 100–300 字符短 JSON API 卡片）**。

## 1. 全量 1,252 条统一零元数据对比（`Full_1252`）

| 候选池环境 | 配置 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |
|---|---|---|---|---|---|---:|
| `RegimeA_CleanCode` | `0_qwen3_dense` | 0.2995 | 0.5296 | **0.6366** | 0.3998 | 36.3% |
| `RegimeA_CleanCode` | `1_fam_pred_soft (0 metadata)` | 0.3419 | 0.5751 | **0.6821** | 0.4433 | 31.8% |
| `RegimeA_CleanCode` | `2_fam_soft + O(1)_profile (w=0.3)` | **0.3387** (-0.0032 ns) | **0.5927** (+0.0176 **) | **0.6901** (+0.0080 ns) | **0.4482** (+0.0050 ns) | 31.0% |
| `RegimeA_CleanCode` | `3_fam_soft + bge_zeroshot (w=0.5)` | **0.3538** (+0.0120 ns) | **0.5879** (+0.0128 ns) | **0.6973** (+0.0152 *) | **0.4555** (+0.0123 ns) | 30.3% |
| `RegimeA_CleanCode` | `4_fam_soft + sra_distilled_transfer (w=0.5)` | **0.3522** (+0.0104 ns) | **0.5895** (+0.0144 ns) | **0.6981** (+0.0160 *) | **0.4591** (+0.0158 **) | 30.2% |
| `RegimeB_WebPolluted` | `0_qwen3_dense` | 0.2740 | 0.4832 | **0.5879** | 0.3658 | 41.2% |
| `RegimeB_WebPolluted` | `1_fam_pred_soft (0 metadata)` | 0.3347 | 0.5599 | **0.6661** | 0.4329 | 33.4% |
| `RegimeB_WebPolluted` | `2_fam_soft + O(1)_profile (w=0.3)` | **0.3299** (-0.0048 ns) | **0.5751** (+0.0152 **) | **0.6717** (+0.0056 ns) | **0.4349** (+0.0020 ns) | 32.8% |
| `RegimeB_WebPolluted` | `3_fam_soft + bge_zeroshot (w=0.5)` | **0.3395** (+0.0048 ns) | **0.5647** (+0.0048 ns) | **0.6669** (+0.0008 ns) | **0.4365** (+0.0036 ns) | 33.3% |
| `RegimeB_WebPolluted` | `4_fam_soft + sra_distilled_transfer (w=0.5)` | **0.3419** (+0.0072 ns) | **0.5759** (+0.0160 *) | **0.6805** (+0.0144 *) | **0.4456** (+0.0127 *) | 31.9% |

## 2. 严格未见集 `ToolRet-Unseen-627`：零样本 BGE vs 跨基准 SRA 迁移 vs 同域零 Gold 蒸馏

| 候选池环境 | 配置 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |
|---|---|---|---|---|---|---:|
| `RegimeA_CleanCode` | `0_qwen3_dense` | 0.3094 | 0.5295 | **0.6443** | 0.4035 | 35.6% |
| `RegimeA_CleanCode` | `1_fam_pred_soft (0 metadata)` | 0.3557 | 0.5774 | **0.6938** | 0.4518 | 30.6% |
| `RegimeA_CleanCode` | `2_fam_soft + O(1)_profile (w=0.3)` | **0.3525** (-0.0032 ns) | **0.6013** (+0.0239 *) | **0.6970** (+0.0032 ns) | **0.4567** (+0.0049 ns) | 30.3% |
| `RegimeA_CleanCode` | `3_fam_soft + bge_zeroshot (w=0.5)` | **0.3589** (+0.0032 ns) | **0.5901** (+0.0128 ns) | **0.7033** (+0.0096 ns) | **0.4588** (+0.0071 ns) | 29.7% |
| `RegimeA_CleanCode` | `4_fam_soft + sra_distilled_transfer (w=0.5)` | **0.3557** (+0.0000 ns) | **0.5901** (+0.0128 ns) | **0.7033** (+0.0096 ns) | **0.4603** (+0.0085 ns) | 29.7% |
| `RegimeA_CleanCode` | `5_fam_soft + toolret_indomain_zero_gold_distill (w=0.5)` | **0.3620** (+0.0064 ns) | **0.6156** (+0.0383 **) | **0.7081** (+0.0144 ns) | **0.4671** (+0.0153 *) | 29.2% |
| `RegimeB_WebPolluted` | `0_qwen3_dense` | 0.2871 | 0.4721 | **0.5869** | 0.3685 | 41.3% |
| `RegimeB_WebPolluted` | `1_fam_pred_soft (0 metadata)` | 0.3477 | 0.5630 | **0.6715** | 0.4403 | 32.9% |
| `RegimeB_WebPolluted` | `2_fam_soft + O(1)_profile (w=0.3)` | **0.3397** (-0.0080 ns) | **0.5821** (+0.0191 *) | **0.6794** (+0.0080 ns) | **0.4410** (+0.0007 ns) | 32.1% |
| `RegimeB_WebPolluted` | `3_fam_soft + bge_zeroshot (w=0.5)` | **0.3445** (-0.0032 ns) | **0.5678** (+0.0048 ns) | **0.6667** (-0.0048 ns) | **0.4368** (-0.0035 ns) | 33.3% |
| `RegimeB_WebPolluted` | `4_fam_soft + sra_distilled_transfer (w=0.5)` | **0.3541** (+0.0064 ns) | **0.5774** (+0.0144 ns) | **0.6778** (+0.0064 ns) | **0.4507** (+0.0104 ns) | 32.2% |
| `RegimeB_WebPolluted` | `5_fam_soft + toolret_indomain_zero_gold_distill (w=0.5)` | **0.3493** (+0.0016 ns) | **0.5949** (+0.0319 **) | **0.6699** (-0.0016 ns) | **0.4472** (+0.0069 ns) | 33.0% |