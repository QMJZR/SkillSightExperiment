# 后续实验路线与执行 Checklist（2026.12 – 2027.05）

> **制定日期**：2026-12-11
> **最后更新**：2026-12-13（阶段 1–4 + P0–P7 + P8 二轮代码级审计满配封板全部完成）
> **依据文档**：`交接文档_20261207.md`（2026-12-13 更新版）、`docs/08_最终统一口径表.md`（满配封板唯一准绳）、`docs/09_实验二轮深度审计与完善清单.md`
> **毕设题目**：基于功能感知重排的智能体技能检索研究（导师已定稿，智能化软件工程专业）
> **核心主线**：分析缺陷（已完成） → 设计多信号重排方法（已完成） → 验证评估与边界分析（已完成）
> **口径提示**：下方第 0–3 节保留了 2026-12-11 各阶段推进时的历史执行留痕（如早期全量基线与单信号原型数字）；**所有最终对外引用与论文写作唯一口径，一律以 `docs/08_最终统一口径表.md` 为准**。

---

## 0. 当前基线与前置完成项（已完成）

- [x] **基线复现（8k, Macro R@10）**：BM25 `64.04` / Dense `66.00` / SkillSight `86.09` / Reranker `54.23`
- [x] **测量偏差与失败分层审计**：领域不匹配（占原失败 `45.8%`，fail@10 `27.1% → 14.7%`）、功能不匹配 FM（validation 估计 present `35.5%`、rank-1 主因 `16.0%`）、排序错误（`<1pp`）
- [x] **FM 类型学与单信号原型**：75 条 FM 六分类；族先验（Dense `+14.85pp`，SkillSight `+2.32pp`）、可执行性过滤（bigcode `+5.16pp`）、约束重排原型、模块级 API 覆盖度诊断（负结果）
- [x] **九章分析版初稿**：`docs/初稿/论文初稿_全.md`（约 1.5 万字）与 `docs/初稿/数字核对.md`

---

## 阶段一：搭建统一多信号重排管线（第 1 个月 · 2026.12 – 2027.01）✅ 已完成

**阶段目标**：将零散的干预脚本收敛为统一的离线多信号重排脚本 `rerank.py`，产出端到端主表与消融表。

### 1.1 统一重排框架实现（`rerank.py`）
- [x] **规范化四路输入信号接口**（`outputs/audit_20261123/rerank.py`）：
  - [x] 稠密分数 `s_dense`（per-query min-max 归一化，基于 Qwen3-Embedding-0.6B 8k Top-100 候选）
  - [x] 词法分数 `s_lex`（全库 IDF Okapi BM25，Top-100 候选内 min-max 归一化）
  - [x] 领域特征 `family_match`（严格 5-fold 折外预测 OOF TF-IDF + LR，全库准确率 `99.81%`，非 web 准确率 `97.80%`；真实 `skill_id` 前缀作 Oracle 上界对照）
  - [x] 功能特征 `func_score`（整合 `exec_filter.py` 代码可执行性特征 + `constraint_prototype.py` 显式约束词匹配，覆盖 `2,040/5,400` query）
- [x] **实现融合策略**：
  - [x] **线性加权融合（主方法）**：仅在 validation 200 条上网格搜索权重（Dense: `1.0, 0.05, 1.0, 0.05`；SkillSight: `1.0, 0.3, 2.0, 0.0`），同时汇报全量 5,400 与严格未见 Holdout 5,200
  - [x] **倒数排名融合 RRF（无参对照基线，`k=60`）**：Dense 上 RRF 4-signal `0.7518`（+9.18pp）低于线性加权 `0.8055`（+14.55pp），实证解释了加权融合优于等权 RRF 的原因

### 1.2 全流程评测与历史缺口补齐
- [x] **端到端主表与消融表**（`rerank_eval_summary.md` / `rerank_eval_all.csv`）：
  - [x] **Dense**：`R@10 0.6600 → 0.8055`（+14.55pp，Holdout `+14.16pp`），`R@1 0.4190 → 0.5525`（比纯族先验再高 `+1.38pp`），`FPER 17.6% → 11.8%`（3/17 → 2/17），`FVA@5 81.2%`
  - [x] **SkillSight（归一化尺度新发现）**：`R@10 0.8609 → 0.9082`（OOF 族先验 `+4.73pp`，Oracle `0.9202` `+5.93pp`），`fail@10 8.7% → 5.8%`（削减 33.3% 剩余失败），且 `FVA@5` 保持 `62.5%` 零损失
- [x] **补齐历史缺口 1（交接文档 8.2#5）**：完成 Dense vs SkillSight 统一失败分层对照表（`failure_stage_decomposition_dense_vs_skillsight.md`）
- [x] **补齐历史缺口 2（交接文档 8.2#4）**：完成 `validation` 分任务 FM 估计与 95% Wilson CI（`validation_fm_per_task_ci.md`：`bigcodebench` `48.6% [34.1%, 65.9%]`，`toolqa` `40.4% [27.0%, 55.5%]`）

> **检查点 1（2026-12-11 已提前通过）**
> - `rerank.py` 与两项缺口脚本均已跑通并同步至 `repo_staging/`，可正式转入**阶段二（功能感知特征靶向探索）**。

---

## 阶段二：功能感知特征（Stage 2）靶向探索（第 2–3 个月 · 2027.01 – 2027.03）

**阶段目标**：针对族先验过滤后剩余的 `14.7%` fail@10 功能不匹配空间，探索比“模块级覆盖度”和“表层可执行性”更细粒度的离线功能信号，支撑题目中的“功能感知重排”。

### 2.1 路线 A：函数级 AST / 细粒度 API 信号（针对 `bigcodebench` 核心 API 缺失，占 FM 30.7%）
- [x] **Step 1 — Oracle 上界快检（通过！分离度与上界增益显著）**（`ast_api_diagnose.py` / `ast_api_summary.md`）：
  - [x] `bigcodebench` 1,140 条答案代码 Python `ast` 解析率 **100.0%**（1,138 条含非空非内置函数级调用）
  - [x] Gold vs FM 分离度大幅超越旧模块级（旧 gap `0.183`）：代码块函数级覆盖 `cov_code` 在 `pilot 核心 API 缺失` 上达 **`0.560 vs 0.238`（gap `+0.322`，AUROC `0.793`）**，在 `validation FM` 上达 **`0.560 vs 0.260`（gap `+0.300`，AUROC `0.782`）**
  - [x] 叠加族先验后的 Oracle 重排净增益（彻底打破此前 `exec_filter` 的 `+0.00pp` 零增量）：Dense `R@5 +4.14pp`（`0.7193→0.7607`）、`R@1 +3.55pp`；SkillSight `R@10 +3.26pp`（`0.8649→0.8975`）、`R@5 +4.18pp`
- [x] **Step 2 — 推理期合法特征构建（已完成！1,140/1,140 全量跑通并接入 `rerank.py`）**（`bc_predict_apis_llm.py` / `bc_pred_api_all_summary.md`）：
  - [x] 使用 `glm-5.3-flash` 对全量 1,140 条 `bigcodebench` query 零答案泄漏预测函数级 API（**1,140/1,140，0 报错**，vs AST Oracle Precision `0.709` / Recall `0.676` / F1 `0.673`）
  - [x] 推理期 Gold vs Val FM 区分度达 **`AUROC = 0.749`**（`cov_code`: `0.539 vs 0.273`，gap `+0.266`）；在 BigCodeBench 叠加族先验后带来 SkillSight **`R@10 +2.78pp` / `R@5 +3.10pp`**、Dense **`R@5 +3.50pp` / `R@1 +2.32pp`** 净增益
  - [x] 正式接入 `rerank.py`（升级为 `func_v2`）：全量 5,400 主表中 **Dense FPER 从 `17.6% (3/17)` 降至 `5.9% (1/17)`**（`R@1 +1.77pp`、`R@10 0.8063`），**SkillSight `family_oof+func_v2` 达 `R@1 0.6040` / `R@10 0.9127`（`+5.18pp`）、FPER 减半至 `6.2% (1/16)` 且 `FVA@5` 零损失**

### 2.2 路线 B：轻量级 LLM 功能槽匹配 Pilot（针对计算步骤缺失 26.7% / 数据源错配 13.3%）✅ 已完成
- [x] **小样本结构化抽取与打分**（`val_slot_rerank_pilot.py` / `val_slot_rerank_summary.md`）：
  - [x] 使用 `glm-5.3-flash` 对 **validation 200 queries × 族先验后 Top-15 = 3,000 pairs** 完成三槽位（`action` / `input_source` / `output_contract`）零泄漏打分（`2,996/3,000`，成功率 `99.87%`）
- [x] **净增益与分任务边界评估**：
  - [x] 全量 200 条（叠加 `Dense + family_oof` 之上）：**R@1 `0.3367 → 0.3996`（`+6.29pp`）**、**R@5 `0.5475 → 0.5829`（`+3.54pp`）**、**R@10 `0.6775 → 0.6892`（`+1.17pp`）**、**MRR@10 `0.5013 → 0.5605`（`+5.92pp`）**
  - [x] 非代码 5 任务（`n=158`）：**R@1 `+6.54pp`**、**R@5 `+3.48pp`**；其中 `toolqa` **R@1 `+11.3pp`**（Gold vs FM AUROC `0.791`）、`theoremqa` **R@5 `+10.7pp`** / **R@1 `+7.1pp`**、`logicbench` AUROC `0.792`
  - [x] 明确任务边界：`medcalcbench` 上轻量级 LLM 槽打分 Gold vs FM AUROC 仅 `0.356`（医学公式变体易混淆），与代码任务（路线 A 1-call/query AUROC `0.749` 优于路线 B `0.614`）及显式约束规则形成互补

> **检查点 2（2026-12-11 已提前正向通过！）**
> - **正向定型**：路线 A（代码任务推理期函数级 API 覆盖度）与路线 B（非代码任务结构化功能槽匹配）均在族先验之上取得显著净增益与高 AUROC，**无需触发纯诊断降级方案**，可直接推进阶段三（外部效度验证）或进入论文三段式重组。

---

## 阶段三：外部效度与结论边界验证（第 4 个月 · 2027.03 – 2027.04）✅ 已完成

**阶段目标**：检验 SRA-Bench（含 `97.6%` `web_` 通用技能）上“第一层领域不匹配占主导”的结论在不同候选池结构下的泛化边界（交接文档 8.1#1）。

### 3.1 跨数据集离线检索对照（ACL 2025 ToolRet）
- [x] **数据集遴选与接入**（`outputs/external_toolret/download_toolret.py`）：接入公开工具检索基准 **ToolRet**（6 个代码/推理子任务共 `1,252` 条 query），构造**干净均衡池（Regime A，`3,794` 工具，`0%` web）**与**Web 污染池（Regime B，`41,086` 工具，`90.8%` web）**双对照
- [x] **三步分层复现**（`external_toolret_eval.py` / `external_toolret_summary.md`）：
  - [x] **Stage 1（5-fold OOF 领域先验，全量 1,252 条）**：干净池 `R@10 0.3498 → 0.4816`（`+13.18pp`），Web 污染池 `0.2492 → 0.4018`（**`+15.26pp`**，与 SRA-Bench `+14.48pp` 高度吻合）
  - [x] **Stage 2（LLM 结构化功能槽重排，分层 120 条 × Top-10，1,872/1,872 对 0 报错）**：在干净池上叠加族先验后再获 **`R@1 +5.00pp`（`0.2500→0.3000`）**、**`R@5 +4.17pp`（`0.3667→0.4083`）**、`MRR@10 +3.77pp`；在 Web 污染池上获 `R@1 +2.50pp`、`R@5 +1.67pp`
- [x] **边界结论提炼**：跨领域污染规模随通用干扰项比例放大，而在候选池更干净的生态下，功能感知重排（Stage 2）的相对贡献显著凸显，验证了多信号重排框架的跨基准普适性

> **检查点 3（2026-12-11 已提前完成）**
> - 全部实验阶段（阶段一、二、三）均已收官并备份至 GitHub，可正式进入**阶段四（三段式毕设论文重组与数字终审）**。

---

## 阶段四：结果冻结与三段式论文重组（第 5 个月 · 2027.04 – 2027.05）✅ 已完成

### 4.1 章节结构重组（复用初稿素材，按毕设三段式重排）
- [x] **完整重组正稿**：已生成 `docs/毕设正稿/毕业论文_全稿.md`（保留原 `docs/初稿/` 归档不变），严格按导师定稿的三段式组织为五章（第 1 章 绪论与相关工作 → 第 2 章 现有技能检索缺陷与失败分层审计 → 第 3 章 融合领域与功能感知的多信号重排方法 → 第 4 章 实验验证与性能评估 → 第 5 章 总结与展望）
- [x] **参考文献 Venue 核对**：已核对 `[9]` ToolRet（Findings of ACL 2025）、`[12]` API-Bank（EMNLP 2023）、`[13]` ToolLLM（ICLR 2024），其余 2026 年预印本规范著录 arXiv 编号

### 4.2 口径与数字终审
- [x] 已生成 `docs/毕设正稿/数字核对_v2.md`，逐表复核全部核心数字并与 `results/` CSV 严格对齐（Dense `66.00 → 0.8063` / FPER `17.6% → 5.9%`；SkillSight `86.09 → 0.9127` / FPER `12.5% → 6.2%`；BigCodeBench 推理期函数级 API AUROC `0.749`；Validation 槽匹配 R@1 `+6.29pp`；ToolRet 双池对照 `+13.18pp` vs `+15.26pp`）
- [x] 全文术语对齐导师定稿版：统一使用**“融合领域特征与功能感知打分的多信号重排”**，已剔除“分阶段”“三个模块”旧提法，严格遵守写作边界与 `author-verified` 单人标注声明

### 4.3 实验收口加强（P0 全部完成）
- [x] **配对 Bootstrap 显著性检验（10,000 次双侧）**（`significance_tests.py` / `significance_tests.md`）：SRA-Bench 全量/Holdout、BigCodeBench 1,140、Validation 200 及 ToolRet 干净池 Stage 2（R@5 `p=0.0108 *` / MRR@10 `p=0.0202 *`）核心增量均通过统计显著性检验并写入正稿
- [x] **4 张高清论文插图**（`make_thesis_figures.py` → `docs/毕设正稿/figures/fig1–fig4.png/.pdf`）：失败分层、多信号消融与 FPER、BigCodeBench 粒度演化、ToolRet 双池生态迁移，已嵌入正稿
- [x] **4 条代表性 Case Study**（`extract_case_studies.py` / `case_studies.md`）：`bigcodebench_00051`、`toolqa_00166`、`medcalcbench_00764`、`Q034B`，已作为第 4.5 节写入正稿

### 4.4 高价值防挑刺加分实验（P1 全部完成）
- [x] **P1-1：SkillSight + 族先验之上的 Validation 200 功能槽匹配**（`val_slot_skillsight_pilot.py` / `val_slot_skillsight_summary.md`）：在最强基线 SkillSight + OOF 族先验之上额外带来 **R@1 `+4.62pp (**)`、R@5 `+6.62pp (***)`、R@10 `+4.08pp (***)`（`0.7704→0.8113`）、MRR@10 `+4.64pp (***)`**，`fail@10` 从 `19.0%` 再降至 `15.5%`
- [x] **P1-2：ToolRet 外部基准神经稠密检索对照（`BAAI/bge-small-en-v1.5`）**（`external_toolret_dense.py` / `external_toolret_dense_summary.md`）：全量 1,252 条 Stage 1 干净池 `+11.42pp (***)` / 67.8% 污染池 `+13.58pp (***)`；分层 120 条 Stage 2 功能槽在干净池再增 **R@1 `+10.00pp (***)` / R@5 `+6.67pp (***)` / MRR@10 `+8.08pp (***)`**，污染池再增 **R@1 `+10.00pp (***)` / R@5 `+5.83pp (**)` / MRR@10 `+7.88pp (***)`**

### 4.5 效率—精度帕累托突破（P2 全部完成）
- [x] **P2-1：跨 6 任务 $O(1)$ Query 侧功能画像重排（Validation 200，1 次调用/query，15× 加速）**（`val_query_profile_o1.py` / `val_query_profile_o1_summary.md`）：离线匹配仅 `16 ms/query` 覆盖全量 Top-100，在 Validation 200 上全面反超 15 次成对打分（SkillSight 之上 **R@1 `+5.63pp (**)` / R@5 `+10.21pp (***)` / R@10 `+7.25pp (***)`**，`fail@10` 降至 `11.5%`，`medcalcbench` 达 `R@10=1.000`）
- [x] **P2-2：MedCalcBench 长查询尾部截断消融**（`medcalc_tail_ablation.py` / `medcalc_tail_ablation_summary.md`）：定位 73.1% 临床病历超过 1,400 字符导致尾部 `Task:` 丢失，改用 Head+Tail 截断后 Gold vs FM AUROC 从 **`0.356` 跃升至 `1.000`（`0.984 vs 0.619`）**
- [x] **P2-3：严格未见 Holdout（600 条，每任务 100 条）泛化验证**（`holdout600_query_profile_o1.py` / `holdout600_query_profile_o1_summary.md`）：固定验证集 `w=0.5`，Dense 与 SkillSight 全部 6 个任务全线正向提升——Dense **R@1 `+4.06pp (***)` / R@5 `+2.73pp (***)` / R@10 `+1.78pp (***)`**；SkillSight **R@1 `+5.04pp (***)` / R@5 `+3.33pp (***)` / R@10 `+2.42pp (***)`（`0.8840→0.9082`，`fail@10` 降至 `5.7%`）**

### 4.6 全量终极收官实验（P3 全部完成）
- [x] **P3-1：SRA-Bench 全量 5,400 / 严格未见 Holdout 5,200 终极多信号重排（`func_v3`）**（`sra5400_query_profile_o1.py` / `sra5400_o1_rerank_eval.py` / `sra5400_o1_rerank_summary.md`）：
  - [x] 5,400/5,400 全量 $O(1)$ 画像零报错生成，离线匹配仅 `6.0 ms/query`；
  - [x] **Dense + `func_v3`**：全量 **R@1 `0.5762 (+3.74pp ***)` / R@5 `0.7824 (+1.74pp ***)` / R@10 `0.8125 (+15.25pp vs base, +0.77pp *** vs fam)`**，Holdout `0.8163`，**FPER `5.9% (1/17)`**；
  - [x] **SkillSight + `func_v3`**：全量 **R@1 `0.6286 (+3.80pp ***)` / R@5 `0.8720 (+2.55pp ***)` / R@10 `0.9252 (+6.43pp vs base, +1.70pp *** vs fam)`**（Holdout `0.9282`，Oracle `0.9337`），`fail@10` 压至 `4.6%–4.8%`，`FVA@5` 反升至 **`68.8%`（+6.3pp）**，`medcalcbench` 1,100 条达 **`R@10=1.000`**
- [x] **P3-2：ToolRet 同款 `Qwen3-Embedding-0.6B`（V100 GPU 1 全量 41,086 工具）外部效度终极验证**（`v100_encode_toolret_qwen3.py` / `eval_toolret_qwen3.py` / `external_toolret_qwen3_summary.md`）：Stage 1 干净池 `+7.03pp (***)` vs 90.8% 污染池 `+10.38pp (***)`；Stage 2 干净池再获 **R@1 `+5.00pp (*)` / R@5 `+7.50pp (***)` / MRR@10 `+4.02pp (**)`**

### 4.7 深度拓展与帕累托闭环（P4 阶段 · 全部完成）
- [x] **P4-2：ToolRet 全量 1,252 条 $O(1)$ 查询侧功能画像（`func_v3` 跨基准对称验证）**（`eval_toolret_qwen3_o1.py` / `external_toolret_qwen3_o1_summary.md`）：1,252/1,252 零报错（离线 Top-100 仅 `7.0 ms/query`），揭示关键方法边界——$O(1)$ 画像在操作名明确的 `craft_Vqa`（R@1 `+3.50pp` / R@10 `+2.00pp`）和 `gorilla_pytorch`（R@5 `+6.98pp`）上有效，但在占 ToolRet 40%+ 的不透明模型卡检索（`gorilla_huggingface`/`gorilla_tensor`）上无法仅凭查询盲猜模型 ID，必须依赖候选条件化的 $O(K)$ 重排
- [x] **P4-1：V100 蒸馏轻量级功能感知 Cross-Encoder（零 Gold 泄漏 · 零 LLM 推理开销）**（`prepare_ce_distill_data.py` / `v100_distill_ce.py` / `eval_ce_distill.py` / `ce_distill_eval_summary.md`）：
  - [x] 在 V100 GPU 0 上用 1,123 条无标注查询（33,129 对，严格零 Gold 标签、与 Unseen-4,277 零交集，Head+Tail 截断）蒸馏 `BAAI/bge-reranker-base`（3 轮 `1,059s`，推理 `79.4 ms/query`、**0 次 LLM API 调用**）
  - [x] **零样本灾难性退化 vs 蒸馏后彻底逆转（Unseen-4,277，128,208 对）**：零样本 `bge-reranker-base` 叠加族先验仍拉低 Dense R@1 `-4.02pp (***)`、SkillSight R@1 `-5.01pp (***)`；蒸馏后单模型 R@10 暴涨 `+17.60pp`（Dense）/`+20.25pp`（SkillSight），叠加 `family_oof` 达 **Dense R@1 `+2.75pp (***)` / R@5 `+1.55pp (***)` / R@10 `0.8133 (+0.40pp ***)`**、**SkillSight R@1 `+2.05pp (***)` / R@5 `+3.23pp (***)` / R@10 `0.9370 (+1.69pp ***)`（`fail@10` 降至 `4.4%`）**
  - [x] **Holdout-600 帕累托闭环**：零 LLM 蒸馏重排器达 SkillSight R@10 **`0.9076 (+2.36pp ***)`**，以 **0 次 LLM 调用** 复现 $O(1)$ LLM 教师（`0.9082, +2.42pp ***`）**97.5%** 的 R@10 净增益
- [x] **P4-3：超参敏感性宽平台分析 + 跨 LLM 模型无关性消融**：
  - [x] `sensitivity_analysis.py` / `sensitivity_summary.md`：Holdout 5,200 上 7×7 网格扫频显示，在 `w_fam ∈ [0.5, 3.0]`、`w_func ∈ [0.2, 0.7]` 宽平台内，SkillSight R@10 稳定在 **`[0.9219, 0.9304]`（极差仅 `0.85pp`，峰值 `0.9327`）**，Dense 稳定在 **`[0.8068, 0.8182]`（极差仅 `1.14pp`）**
  - [x] `val_o1_cross_llm_ablation.py` / `val_o1_cross_llm_ablation.md`：Validation 200 上换用完全不同的 `deepseek-v4.1-flash` 生成 $O(1)$ 画像，Dense R@10 **`0.7192 (+4.17pp ***)`** vs GLM `0.7188 (+4.13pp ***)`，SkillSight R@10 **`0.8467 (+7.62pp ***)`** vs GLM `0.8429 (+7.25pp ***)`，证明方法不绑定特定闭源 LLM
- [x] **P4-4：升级 5 张高清论文插图与全稿/核对表/交接文档/三端同步**：更新 `fig2`/`fig4` 并新增 `fig5_pareto_and_sensitivity.png/.pdf`，全量同步正稿、核对表、交接文档、GitHub 及腾讯云 COS

### 4.8 互补融合、跨基准迁移与答辩演示系统（P5 阶段 · 全部完成）
- [x] **P5-1a：蒸馏 CE 与 `func_v3` 互补融合及 FVA@5/FPER 评测**（`eval_ce_funcv3_fusion.py` / `ce_funcv3_fusion_summary.md`）：Unseen-4,277 上 0-LLM 蒸馏 CE 单独达 SkillSight R@10 `0.9370 (+1.69pp ***)`（反超 1-LLM 教师 `func_v3 0.9323`，`bigcodebench` 达 `0.9285 +6.22pp`，FVA@5 升至 `66.7%`）；两者 Hybrid 融合再刷新最高纪录——**SkillSight R@1 `0.6463 (+3.92pp ***)` / R@5 `0.8963 (+3.51pp ***)` / R@10 `0.9389 (+1.88pp ***)`**、**Dense R@1 `0.5945 (+4.35pp ***)` / R@5 `0.7958 (+1.97pp ***)` / R@10 `0.8154 (+0.60pp ***)`**（Dense FPER 压至 `8.3%`）
- [x] **P5-1b：SRA-Bench 蒸馏 CE 跨基准零样本迁移至 ToolRet（全量 1,252 条）**（`v100_toolret_ce_transfer.py` / `eval_toolret_ce_transfer.py` / `external_toolret_ce_transfer_summary.md`）：0 条 ToolRet 训练样本、0 次 LLM 调用、`55.2 ms/query`，干净池获 **MRR@10 `+1.37pp (*)`**（`craft_Vqa` R@1 `+10.00pp`，`gorilla_pytorch` R@5 `+9.30pp`，`gorilla_huggingface` 全指标正增），且无灾难性遗忘（对比 SRA-Bench 蒸馏提升 `+20.25pp`）
- [x] **P5-2：零依赖交互式技能检索与功能重排演示系统（`demo/`）**：完成 [demo/server.py](file:///c:/Users/22644/Desktop/NLP学习/实验推进/demo/server.py)、`demo/index.html`、`demo/demo_data.json`（6 任务×4 真实案例实时权重滑块 + 756 技能自定义 Query 沙盒）并通过 HTTP 端到端自检

### 4.9 端到端下游智能体执行验证（P6 阶段 · 已完成）
- [x] **P6-1：端到端下游任务准确率验证（200 条严格未见查询 × 5 条件 = 1,000 次执行）**（`e2e_agent_eval.py` / `e2e_agent_eval_summary.md`）：
  - [x] `Zero_Skill` `63.0%` → `Dense_Base` `65.5%` → **`Dense_Rerank` `68.5%`（`+5.5pp *` vs Zero-Skill，`+3.0pp` vs Dense Base）**；`SkillSight` 在 `logicbench` 上 `78% → 82%`（`+4.0pp`）
  - [x] **强因果验证**：全部 800 次带技能执行中，Top-3 命中 Gold 时准确率 **`72.1%`** vs 未命中 **`58.4%`（`+13.7pp`）**；Dense 救回子集（n=17）由 `52.9% → 64.7%`（`+11.8pp`），SkillSight 救回子集（n=25）由 `80.0% → 84.0%`（`+4.0pp`）
  - [x] **揭示上下文注入新洞见**：在 `medcalcbench` 上 Top-3 塞入过多高相似同族近邻计算器（FM）反而比无关 `web_` 更易干扰 Agent（`88% → 82%`），直接论证了追求 **Top-1 精度（R@1）** 与自适应截断的重要性
- [x] **P6-2：同名逆转蒸馏 `BAAI/bge-reranker-v2-m3`（568M 长上下文 `max_len=768` · V100 GPU 1）**（`v100_distill_bge_v2_m3.py` / `eval_bge_v2_m3_distill.py` / `ce_bge_v2_m3_eval_summary.md`）：
  - [x] 直接呼应第 2 章反派基线（零样本 `54.23`），零 Gold 蒸馏 2 轮（`2,127s`，推理 `292.6 ms/query`，**0 次 LLM 调用**）
  - [x] **Unseen-4,277**：彻底逆转零样本退化（`fam+v2m3_zeroshot` R@1 `-1.85pp/-1.80pp ***`）——蒸馏后 **Dense 达 R@1 `0.5809 (+2.98pp ***)` / R@10 `0.8138 (+0.44pp ***)`**；**SkillSight 达 R@1 `0.6344 (+2.74pp ***)` / R@5 `0.8894 (+2.82pp ***)` / R@10 `0.9386 (+1.85pp ***)`（`fail@10 4.3%`，单模型 `0.9288` 亦反超 `family_oof`）**
  - [x] **Holdout-600**：SkillSight + 蒸馏 `v2-m3` 达 **R@10 `0.9086 (+2.46pp ***)`**，以 **0 次 LLM 调用直接反超 1-LLM 教师 `func_v3`（`0.9082`）**；与 `bge-reranker-base`（`79.4 ms/q`, `0.9370`）构成清晰的规模—延迟权衡曲线

---

## 附录：全程红线与工程纪律 Checklist

### 三不做原则（全程红线，已严格遵守）
- **不重训全库稠密检索器**（算力受限，且实证瓶颈指向结构与功能重排信号）
- **不在 17 条样本上反复微调约束词规则覆盖率**（严防小样本过拟合）
- **不用 LLM 充当第二标注者计算 human-human κ**（全文如实表述为 `LLM 预标 + 单人逐条核验 (author-verified)`；仅在未来考虑期刊/会议投稿时再补真人第二标注者 100 对）

### 环境、备份与安全纪律（长期有效）
- **GPU 服务器规范**：共享 V100 严禁占用卡 2；编码统一走 `encoder_v100.py`（强制 FP16 + mem-efficient SDPA，关闭 GQA math 退回以防 8k OOM）
- **LLM API 规范**：OpenCode Go 必须走 `/inference/go/openai/v1` 前缀（防 402 余额扣费）；避开 `glm-5.3` 纯推理模型，使用 `glm-5.3-flash` 或 `deepseek-v4.1-flash`（`max_tokens >= 4000`）
- **三端备份与密钥隔离**：服务器 `/root/skillret` 存在定期清理风险，每次实验跑完立即同步结果至本地 `repo_staging/`、腾讯云 COS（`rclone`）及 GitHub；**严禁向 Git 仓库提交 `providers.json` 或含明文密钥的交接文档**

---

## 审查后续加固实验（2026-12-11，按 `06_实验审查与改进建议.md` 逐项落地）

> **历史留痕**：本节保留 2026-12-11 P7 阶段执行快照，其中部分早期数值（如 `0.8173`、`0.9361`、`58.1%`、`72.0%` 等）均已由下方 **P8 满配封板（2026-12-13/15）** 与 **`docs/08_最终统一口径表.md`** 取代。

详见 [06_实验审查与改进建议.md](06_实验审查与改进建议.md)：

- [x] **P0-1**：Query 侧 5-fold OOF 任务分类器 + 双向软概率领域匹配 `fam_pred_soft`（`query_task_classifier_p01.py` / `p01_query_task_classifier_summary.md`）：SRA-Bench query 分类准确率 **99.20%**（任务名文本出现率 0.11%），`fam_pred_soft` 与已知 $t_q$ 在 Dense（`0.8052` vs `0.8049`, `ns`）和 SkillSight（`0.9079` vs `0.9082`, `ns`）上统计无差异；ToolRet query 分类 **93.05%**，`fam_pred_soft` 在干净池 `+4.55pp ***` → 污染池 `+7.83pp ***`
- [x] **P0-2 + P1-5**：严格未见 `Unseen-4,277` 单一口径统一主表（零元数据 `fam_pred_soft` + Holm-Bonferroni 多重比较校正 + Val-200 零泄漏 7×7 灵敏度 + 学生 vs 教师直接 Bootstrap，`p02_unified_unseen4277_master.py` / `p02_unified_unseen4277_summary.md`）：Dense `func_v3 0.8161` / `Hybrid 0.8173 (+15.14pp ***)`；SkillSight `func_v3 0.9328` / `CE_base 0.9361 (+0.33pp vs teacher, p=0.0304 *)` / `Hybrid 0.9390 (+6.65pp ***)`
- [x] **P0-3**：严格对齐族先验后残余失败口径重算 FM 估计与总体回权（`p03_fm_post_family_recompute.py` / `p03_fm_aligned_summary.md`）：残余 `fail@10`（n=54）样本 `26.3% [16.1%, 38.9%]` / 回权 **`28.9%`（4.42pp）**；残余 `fail@5`（n=77）回权 **`29.6%`（5.23pp）**
- [x] **P0-4**：扩充 100% 人工核验硬负例 FPER 评测集至 **105 条 query**（Dense `n=98`/277 对，SkillSight `n=100`/302 对，严格同族 `n=56/57`，`p04_expanded_fper_eval.py` / `p04_expanded_fper_summary.md`）：Dense 严格同族 Query FPER `50.0% → 32.1% (+10/-0, p=0.0020 **)`，Pair FPER `58.1% → 41.0% (+19/-1, p<0.0001 ***)`；SkillSight 全集 Pair FPER `20.5% → 16.9% (p=0.0074 **)`
- [x] **P0-5**：HyDE / Query2doc 查询扩展受控公平对照（Holdout-600，同款 LLM + 同款 Head+Tail + 同款 `Qwen3-0.6B` V100 重编码，`p05_hyde_query2doc_gen.py` / `v100_encode_hyde_q2d.py` / `p05_hyde_query2doc_eval.py`）：本文 $O(1)$ 结构化画像免 GPU 重编码、延迟低 2.25×、Token 少 45%，Dense R@1 显著超越 `HyDE_Dense (+2.75pp ***)` 与 `Query2doc_Dense (+3.60pp ***)`
- [x] **P1-1**：端到端智能体干预拓展（`p11_e2e_expanded_eval.py` / `p11b_e2e_bigcodebench_sandbox.py` / `p11c_e2e_second_agent_deepseek.py`）：
  - [x] **P1-1a（Unseen-200 × 9 条件，精确 McNemar）**：`Oracle_Gold 72.5% (+9.5pp, p=0.0013 **)`；`Dense_Top1 69.5% (+6.5pp, p=0.0241 *)`；`SkillSight_Rerank_AdaptK`（avg K=1.87）达 **`72.0% (+9.0pp, p=0.0021 **)`**，兑现 Oracle 上界 94.7% 且消除 `medcalcbench` 近邻 FM 干扰（`82% → 90%`）
  - [x] **P1-1b（BigCodeBench 真实 Python `unittest` 沙箱，n=50 严格未见）**：`300/300` 零异常，揭示诚实零结果（6 条件含 `Oracle_Gold` 均为 `46%–52%`，`Oracle_Gold 48.0% == Zero_Skill 48.0%`），界定标准库速查文档 vs 非参数公式/规则的下游价值边界
  - [x] **P1-1c（跨模型 `deepseek-v4.1-flash`，n=80）**：`Zero 77.5%` → `Dense_Base 76.2% (-1.3pp)` → **`Dense_Rerank 78.8% (+1.2pp / +2.6pp vs Base)`** → `Oracle_Gold 80.0%`
- [x] **P1-3 + P1-4**：MedCalc 截断 AUROC 10,000 次 Bootstrap 95% CI（`0.3563 [0.2130, 0.5074] → 1.0000 [1.0000, 1.0000]`）与统一在线延迟/Token/费用/硬件表（`p14_unified_efficiency_table.py` / `p14_unified_efficiency_table.md`）
- [x] **P1-2**：零 Gold 蒸馏 3 种子（42/100/2026）稳健性与同数据 Gold 有监督上界（V100 GPU 1，`v100_p12_multiseed_and_sup.py` / `p12_eval_multiseed_and_sup.py` / `p12_multiseed_and_sup_summary.md`）：Dense `R@1 0.5759±0.0011 / R@10 0.8137±0.0003`（恢复有监督 `0.8157` 增益的 **62.9%**）；SkillSight `R@1 0.6199±0.0008 / R@10 0.9367±0.0008`（恢复有监督 `0.9382` 增益的 **91.9%**，`fail@10 4.4%–4.5%` 优于有监督 `4.6%`）
- [x] **P2 写作与图表修订**：升级 6 张高清论文插图（`fig1`–`fig6`，新增 `fig6_e2e_agent_intervention`）、全面重写 `毕业论文_全稿.md` 与 `数字核对_v2.md`，并同步至 `交接文档_20261207.md`、`repo_staging/`、GitHub 与腾讯云 COS

---

## 实验收紧与工程复现闭环（2026-12-12，按 `07_毕设评审与研究生方向建议.md` 落地）

> **历史留痕**：本节保留 2026-12-12 阶段执行快照，其中 `Pooled-400` 早期数字（`73.2% / 74.5%`）已由下方 **P8 B1 5,600/5,600 零缺失正交实验**（`73.8% / 75.5%`）及 **`docs/08_最终统一口径表.md`** 取代。

- [x] **P1-1d 前瞻性零重叠复现 `Unseen-200B` & 大样本汇总 `Pooled-400`**（`p11d_e2e_prospective_200b.py` / `p11d_e2e_prospective_summary.md`）：
  - 彻底消除自适应 Top-K（`τ=0.25`）的事后设计嫌疑：在完全独立于 `Val-200`、`Train-1,123` 与 `Unseen-200A` 的 `Unseen-200B`（seed=2027，50/任务×4）上冻结 `τ=0.25` 并全程使用零元数据 `fam_pred_soft`；
  - `Unseen-200B` 复现成功：`Zero_Skill 61.5%` → `SkillSight_Rerank(K=3) 71.5%` → **`SkillSight_Rerank_AdaptK 74.5% (+13.0pp, p=0.0001 ***)`**（`medcalcbench 74%→84%`），与 `Oracle_Gold 76.5%` 无显著差异（`p=0.4240 ns`）；
  - `Pooled-400`（n=400，100/任务）统计检验力翻倍：**`SkillSight_Rerank_AdaptK` 达 `73.2% (+11.0pp, p<0.0001 ***)`**，**直接配对显著优于固定 Top-3（`+3.0pp, +17/-5, exact McNemar p=0.0169 *`）**，逼近 `Oracle_Gold 74.5%`（`p=0.4583 ns`）。
- [x] **核心单元测试覆盖**（`tests/test_metrics_and_rerank.py`）：11 项确定性单元测试（`minmax_per_row`、`true_family_of`、`fam_pred_soft`、`rrf_fuse`、`extract_constraints`、`per_query_metrics`、`FPER margin`、`Adaptive Top-K`、`holm_bonferroni`、`mcnemar_acc`、`paired_bootstrap_p`），`11/11 OK`。
- [x] **本地依赖清单与一键复现脚本**：新增 [requirements.txt](file:///c:/Users/22644/Desktop/NLP学习/实验推进/requirements.txt) 与 [scripts/reproduce_main_tables.py](file:///c:/Users/22644/Desktop/NLP学习/实验推进/scripts/reproduce_main_tables.py)，支持从缓存一键跑通单元测试与全部核心主表。
- [x] **最终统一口径表与文档对齐**：新增 [docs/08_最终统一口径表.md](file:///c:/Users/22644/Desktop/NLP学习/实验推进/docs/08_最终统一口径表.md) 冻结唯一对外数字，并全面更新 `交接文档_20261207.md`（第 0、4、7、8、13 节）与 `07_毕设评审与研究生方向建议.md`。

---

## 二轮代码级审计满配封板（P8 · 2026-12-13，按 `09_实验二轮深度审计与完善清单.md` 第二档落地）

- [x] **A1（V100 100.00% 真实 CE 覆盖 + 安全归一化）**：V100 补算 5,043 对缺失 SRA Top-20 候选（`p8_sra_missing_ce_scores.npz`），消除 `0.0` 伪高分缺陷；SkillSight `CE_base_distill` 达 **`0.9367 (+1.74pp ***)`**、`Hybrid` 达 **`0.9395 (+2.01pp ***)`**，3 种子均值 `0.9373 ± 0.0006`（有监督上界 `0.9407`）。
- [x] **A2 + A3（测试期 100% 零元数据门控 + 外部文件归仓）**：`func_v2/v3/Hybrid` 改用预测任务 `t_hat(q)==bigcodebench` 门控（`FP=0, FN=0`）；外部桌面 `标注表_105对.xlsx` 归入 `标注/validation_uncandidate_105_labeled.xlsx` 并建立 `paths_cfg.py`。
- [x] **B1（`5,600/5,600` 零缺失 2×2×3 正交端到端干预 + `τ` 敏感性曲线）**：`Pooled-400` 14 条件 `100.00%` 完成，`Dense_Rerank_Top1 73.2%`（vs `Base_Top1 71.5%`）、`SkillSight_Rerank_AdaptK 73.8%`（vs `Base_AdaptK 73.0%` / vs `Rerank K=3 70.2%`, `+3.5pp, p=0.0013 **`，逼近 `Oracle_Gold 75.5%`），且在 `τ ∈ [0.10, 0.40]` 7 个阈值点上 7/7 全线优于 `Base_AdaptK`。
- [x] **B2（严格归纳式 `Train-1,123` 分类器 + 70 技能冷启动曲线 + `Strict-Unseen-4,217`）**：归纳式 Query 分类 Acc **`98.67%`**（SkillSight `0.9203`）；每类 10 个种子标签（共 **70 个 [`0.27%`]**）即恢复 **84.5%** 领域先验增益；剔除 60 条 `Pilot-100` 后全线再高 `+0.04~+0.30pp`。
- [x] **B3 + C2（ToolRet 100% 零元数据统一评测 + V100 同域零 Gold 蒸馏 + 全库 26k HyDE 对照）**：ToolRet `Unseen-627` 同域零 Gold 蒸馏干净池 R@5 达 **`0.6156 (+3.83pp **)`**、MRR **`0.4671 (+1.53pp *)`**，全面超越零样本 BGE 与跨基准直接迁移；`p05` 新增 26,262 全库一阶段 HyDE/Query2doc 召回对照；单元测试扩充至 **12/12 OK**。

