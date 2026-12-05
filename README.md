# SkillSightExperiment

LLM Agent Skill Retrieval 的失败模式与 Functional Mismatch 研究。当前阶段是 Milestone 1：在 SRA-Bench 上建立 BM25 / Dense / Dense+Reranker 基线，抽样标注失败类型，估计 Functional Mismatch 的占比与排序错误率。

研究计划见 [`docs/01_最终实验计划.md`](docs/01_最终实验计划.md)，标注规则见 [`docs/02_标注手册.md`](docs/02_标注手册.md)。

## 当前状态

更新时间：2026-12-05

| 阶段 | 状态 | 结果 |
|---|---|---|
| 环境与复现（G0） | 通过 | Dense R@10 66.00（8k 重跑，对照 66.09）；SkillSight 86.09（对照 86.13） |
| E1 基线 | 4/4 | BM25 64.04；Dense+Reranker 54.23（负结果） |
| Pilot 抽样 | 完成 | 100 query / 500 pair |
| Validation 抽样 | 完成 | 200 query / 1,000 pair |
| Pilot 标注 | 完成 | 65 条真失败；75 条确认 FM；候选精度 89.3% |
| FPER 对照 | 完成 | E4 17 query：Dense 17.6%，SkillSight 11.8% |
| FM 类型学 | 完成 | 75 条分六类，任务与主类型几乎一一对应 |
| 可执行性过滤 | 完成 | bigcodebench R@10 +5.16pp；门控全量约 +1.09pp |
| 任务族先验 | 完成 | 预测族可替代 ID 前缀；Dense R@10 +14.85pp；FVA@5 −12.5pp |

## 2026-12-05 新增结果

全部 11 个实验的结论见 [`docs/experiments_overview.md`](docs/experiments_overview.md)。分项文档：

- [`docs/fper_dense_vs_skillsight_summary.md`](docs/fper_dense_vs_skillsight_summary.md)：FPER 对照。top-5 口径 Dense 30%、SkillSight 20%；全部构造口径 17.6% / 11.8%。SkillSight 只救回 1 条，且让另外两条错误更严重，说明它的校准不是功能维度的。
- [`docs/fm_taxonomy_summary.md`](docs/fm_taxonomy_summary.md)：75 条 FM 分六类。核心 API 缺失 30.7%，计算步骤缺失 26.7%，数据源错配 13.3%，泛化说明 13.3%，方法错配 12.0%，输出契约 4.0%。bigcodebench 几乎全是 API 与泛化，theoremqa/champ 是步骤缺失，toolqa 是数据源。
- [`docs/exec_filter_summary.md`](docs/exec_filter_summary.md)：可执行性过滤。`exec_score = n_def + n_import + min(n_stmt,20)/5`，对 `exec_score==0` 罚 λ=0.05，只在 bigcodebench 应用。全量 R@10 +0.31pp、bigcodebench +5.16pp；随机惩罚和长度惩罚都掉点，说明信号有效。SkillSight 的 top-5 泛化占比只有 2.5%（Dense 28.9%），所以叠加不上去。
- [`docs/family_prior_summary.md`](docs/family_prior_summary.md)：任务族先验。所有 gold 100% 同族，web 占 corpus 97.6%。TF-IDF+LR 从技能文本恢复任务族，准确率 99.85%；用预测族惩罚跨族候选，Dense R@10 66.00→80.85（+14.85pp）。只惩罚 web 就拿到 97.6% 的收益。代价是 FVA@5 从 100% 掉到 87.5%。
- [`docs/failure_stage_summary.md`](docs/failure_stage_summary.md)：失败分层。fail@10 从 27.1% 降到 14.7%，族先验解释 45.8% 的失败；可执行性过滤在族先验后增量为零；剩余 14.7% 才是 FM 的真实空间。
- [`docs/api_coverage_summary.md`](docs/api_coverage_summary.md)：API 覆盖度负结果。模块级匹配下 gold 覆盖度 0.50、FM 0.32，区分度不足，说明 stage 2 需要函数级或执行级信号。

复现入口：`code/pilot/exec_filter.py`。

## 标注方式

单人工 + 4 个 LLM 预标/对照。人工标签是唯一参考，LLM 只做预标、triage 和一致性对照；不写 inter-annotator agreement。四个模型为 DeepSeek、Qwen、智谱、OpenAI，OpenAI 不通时用前三家多数票。详见 [`docs/03_LLM标注方案.md`](docs/03_LLM标注方案.md)。

## 主要结果

R@10，micro，SRA-Bench 5,400 条 query、26,262 个候选 skill：

| 任务 | BM25 | Dense | SkillSight | Dense+Reranker |
|---|---:|---:|---:|---:|
| theoremqa | 85.81 | 94.78 | 96.12 | 91.03 |
| logicbench | 26.84 | 35.39 | 69.21 | 20.53 |
| toolqa | 80.56 | 50.21 | 91.54 | 72.03 |
| medcalcbench | 63.18 | 99.36 | 99.00 | 50.91 |
| champ | 45.98 | 62.94 | 58.98 | 42.77 |
| bigcodebench | 58.21 | 55.94 | 76.68 | 35.70 |
| **总体** | **64.04** | **66.04** | **86.07** | **54.23** |

三个现象需要保留：

1. BM25 和 Dense 的分任务结果出现双向反转，BM25 在 toolqa 上高 30.35pp，Dense 在 medcalcbench 上高 36.18pp。失败分析不能只用一个 retriever 的失败集代表“现有方法”。
2. SkillSight 在 champ 和 medcalcbench 上略低于 Dense，最强基线不是逐任务最强，所有对比都要分任务报。
3. 通用 cross-encoder 重排是负结果：总体比 Dense 低 11.81pp，只有 toolqa 提升，medcalcbench 掉 48.45pp。分数形状、NaN、截断长度都排查过，512 和 2048 都试过，2048 反而更差。和 ToolRet 的 MonoT5 结论一致。

## 环境

- 4× Tesla V100-SXM2-32GB（SM 7.0）
- Ubuntu 22.04，Python 3.11，torch 2.6.0+cu124
- FP16 推理；V100 不支持实用的 BF16 和 FlashAttention
- 主实验 `max_seq_length=8192`。语料 p99 约 9,970 token，1.9% 文档被截断；32k 在 V100 上会触发 math SDPA 并 OOM

完整环境、补丁和踩坑记录见 [`docs/server_v100_setup.md`](docs/server_v100_setup.md)。

## 仓库结构

```text
.
├── code/
│   ├── encoder_v100.py          # 为 V100 改过的 DenseEncoder
│   ├── patches/                 # 对上游 SkillSight 的 patch
│   └── pilot/                   # 抽样、导出、BM25、Reranker、标注表脚本
├── data/
│   ├── annotations/             # pilot / validation 标注表与 key
│   ├── calibration/             # 30 对校准集
│   └── samples/                 # 分层抽样清单
├── docs/
│   ├── 01_最终实验计划.md
│   ├── 02_标注手册.md
│   ├── 03_LLM标注方案.md
│   └── server_v100_setup.md
├── llm/                         # prompt、provider 配置、调用脚本
├── logs/
├── results/
│   ├── e0_dense_v100.json
│   ├── e0_skillsight_v100.json
│   ├── e1_bm25.json
│   └── pilot/                   # top-100 索引与压缩后的 top-5
└── README.md
```

## 复现步骤

1. 下载数据：`WeihangSu/SRA-Bench`（5,400 query，26,262 skill）。
2. 下载模型：`Qwen/Qwen3-Embedding-0.6B`，revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`。
3. 以上游 `QMJZR/SkillSight` 为基础，应用 `code/patches/encoder_v100.patch`。
4. 安装 `code/requirements-v100.txt`，按 `docs/server_v100_setup.md` 设置 FP16 和 SDPA。
5. 把 `code/pilot/` 放到仓库的 `pilot/` 下，按下面的顺序跑：

```bash
# 全量 Dense / SkillSight
python -m repo.cli --benchmark sra --variants dense skillsight ...

# BM25
python pilot/bm25_eval.py --repo-root ... --out results/e1_bm25.json

# Dense top-100 与 top-5 导出
python pilot/export_dense_topk.py ...

# 分层抽样与标注表
python pilot/sample_queries.py ...
python pilot/make_annotation_sheet.py ...
python pilot/make_annotation_xlsx.py ...

# Reranker
python pilot/rerank_eval.py ...
```

具体参数见各脚本的 `--help` 和 `docs/01_最终实验计划.md` 的 E0–E5。

## 数据与文件说明

- `results/pilot/dense_top5.jsonl.gz`：5,400 条 query 的 Dense top-5，含 skill 名、描述、正文前 1,500 字，用于复现标注表。
- `results/pilot/dense_top100.npz`：Dense top-100 的索引与分数，用于复现 Reranker。
- `data/annotations/*_key.csv`：pair_id 到 skill_id、gold、Dense 排名与分数的映射。标注时应保持盲标，不要打开。
- 以下内容不放进仓库，按需重新生成：Qwen3-Embedding 权重、bge-reranker 权重、SRA-Bench 原始语料、doc embedding 缓存。

## 已知限制

- V100 上 32k 上下文不可行，主实验用 8k，1.9% 文档被截断；Dense 复现差 0.05pp，可以接受。
- medcalcbench 的 Dense R@5 为 98.36%，失败样本不足。validation 计划 160 失败 / 40 成功，实际为 144 / 56，分析时按任务真实失败率回加权。
- SkillSight 在 champ 上比 Dense 低 3.96pp，在 medcalcbench 上低 0.36pp。不能把 SkillSight 当成逐任务上界。
- 标注尚未开始，Functional Mismatch 的占比目前没有数据，不要提前写结论。

## 归属

- `code/pilot/` 为本项目新写。
- `code/encoder_v100.py` 修改自 `QMJZR/SkillSight` 的 `encoder.py`，上游许可见原仓库。
- SRA-Bench、Qwen3-Embedding、bge-reranker 归各自作者所有。
