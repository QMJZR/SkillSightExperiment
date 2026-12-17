# SkillSightExperiment

**基于功能感知重排的智能体技能检索研究（Function-Aware Reranking for LLM Agent Skill Retrieval）**

本项目围绕 **分析缺陷（三层失败审计）→ 设计方法（领域准入 + 功能感知多信号重排 + 自适应注入）→ 验证评估（严格未见、外部效度与正交端到端）** 展开，在主基准 **SRA-Bench**（5,400 queries, 26,262 skills, 6 tasks）与外部基准 **ToolRet**（ACL 2025, 1,252 queries, 3,794 code tools + 37,292 web tools）上系统验证了多信号重排框架的有效性与边界。

> **零基础全流程导读**：首次接触本项目请先读 [`docs/10_项目全流程总览.md`](docs/10_项目全流程总览.md)（含研究主线图、工程数据流、脚本—论文表图溯源地图与复现命令）。
> **核心分工**：领域特征负责跨库准入与粗召回（主攻 R@10），功能感知打分负责同域细粒度区分与首条排序（主攻 R@1/MRR、同族硬负例 FPER 及下游自适应注入）。
> **唯一数字口径**：完整冻结指标与显著性检验见 [`docs/08_最终统一口径表.md`](docs/08_最终统一口径表.md)；二轮代码级审计记录见 [`docs/09_实验二轮深度审计与完善清单.md`](docs/09_实验二轮深度审计与完善清单.md)。

---

## 核心实验结果（2026-12-17 深度审计终审统一口径）

### 1. 严格未见主测试集 `Unseen-4,277`（100% 零元数据 + 严格归纳式门控 + 主模型 100% 真实 CE 覆盖，Holm 校正）

| 底座 | 方法 | 推理成本 | R@1 (Δ vs fam) | R@5 | R@10 (Δ vs base / fam) | MRR@10 | fail@10 |
|---|---|---|---:|---:|---|---:|---:|
| Dense | `0_base` | `0` | 0.4262 | 0.6116 | **0.6659** | 0.5821 | 26.4% |
| Dense | `1a_fam_pred_soft` (OOF q&s) | `0.8 ms` | 0.5330 | 0.7738 | **0.8102** (`+14.43pp ***`) | 0.7233 | 14.8% |
| Dense | `1c_fam_inductive` (`Train-1123`) | `0.8 ms` | 0.5199 | 0.7628 | **0.8074** (`+14.16pp ***`) | 0.7102 | 15.0% |
| Dense | `3a_func_v3 (1-LLM)` | `3.34 s` | **0.5841** (`+5.11pp ***`) | 0.7897 | **0.8161** (`+15.02 / +0.59pp ***`) | 0.7626 | 14.3% |
| Dense | `5a_CE_base_distill (0-LLM)` | `79.4 ms` | 0.5752 (`+4.22pp ***`) | 0.7902 | **0.8143** (`+14.85 / +0.41pp ***`) | 0.7578 | 14.6% |
| Dense | `6a_Hybrid (v3+CE_base)` | `1 LLM + CE` | **0.5917** (`+5.87pp ***`) | **0.7963** | **0.8168** (`+15.09 / +0.66pp ***`) | **0.7710** | 14.3% |
| Dense | `6b_Hybrid (v3+CE_v2m3)` | `1 LLM + CE` | 0.5897 (`+5.67pp ***`) | 0.7940 | **0.8171** (`+15.13 / +0.69pp ***`) | 0.7688 | 14.3% |
| SkillSight | `0_base` | `0` | 0.5611 | 0.8062 | **0.8726** | 0.7578 | 7.6% |
| SkillSight | `1a_fam_pred_soft` (OOF q&s) | `0.8 ms` | 0.6056 | 0.8595 | **0.9194** (`+4.68pp ***`) | 0.8080 | 4.9% |
| SkillSight | `1c_fam_inductive` (`Train-1123`) | `0.8 ms` | 0.6045 | 0.8600 | **0.9203** (`+4.77pp ***`) | 0.8077 | 4.8% |
| SkillSight | `3a_func_v3 (1-LLM)` | `3.34 s` | **0.6439** (`+3.83pp ***`) | 0.8825 | **0.9328** (`+6.02 / +1.34pp ***`) | 0.8379 | 4.1% |
| SkillSight | `5a_CE_base_distill (0-LLM)` | `79.4 ms` | 0.6177 (`+1.21pp *`) | 0.8892 | **0.9367** (`+6.42 / +1.74pp ***`) | 0.8264 | 4.5% |
| SkillSight | `6a_Hybrid (v3+CE_base)` | `1 LLM + CE` | 0.6455 (`+3.99pp ***`) | **0.8970** | **0.9395** (`+6.69 / +2.01pp ***`) | 0.8455 | 4.2% |
| SkillSight | `6b_Hybrid (v3+CE_v2m3)` | `1 LLM + CE` | **0.6543** (`+4.87pp ***`) | 0.8947 | **0.9380** (`+6.55 / +1.87pp ***`) | **0.8481** | 4.2% |

- **冷启动标注效率**：每类仅需 10 个种子技能（共 70 标签，占全库 `0.27%`）即可达非 web 准确率 `91.56%`，在 Dense 上恢复 **84.5%**（SkillSight 上恢复 **63.3%**）领域先验增益；进一步剔除 60 条 Pilot 查询的 `Strict-Unseen-4,217` 全线再高 `+0.04 ~ +0.30pp`（未观察到正向泄漏迹象）。
- **多种子稳健性与有监督上界**：0-LLM 蒸馏 CE 3 种子（42/100/2026）在 SkillSight 上达 `0.9373 ± 0.0006`，恢复同数据 Gold 有监督上界（`0.9407`）增益的 **83.7%**。

### 2. 硬负例排序（FPER）、查询扩展（HyDE）、外部效度（ToolRet）与端到端执行（Pooled-400）

- **扩充人工核验 FPER（`n=105`，`author-verified`）**：Dense 全集 Query FPER 在族先验基础上由 `36.7% → 22.4% (p=0.0001 ***)`（基线 `71.4%`）；严格同族 Query FPER 由 `50.0% → 32.1% (p=0.0020 **)`（基线 `55.4%`），同族 Pair FPER `59.0% → 41.9% (p<0.0001 ***)`；SkillSight 全集 Pair FPER `20.5% → 16.9% (p=0.0074 **)`。
- **查询扩展对比（Holdout-600）**：同池重排本文 $O(1)$ 画像较 HyDE 延迟低 `2.25×`、Token 少 `45%` 且 Dense R@1 胜出 `+2.75pp ***`；26k 全库召回下 SkillSight + 0-LLM 蒸馏 CE（`0.9026`, `79.4 ms`）以 `95×` 速度优势超越全库 HyDE（`0.8988`, `7,518 ms`）。
- **外部效度与同域零 Gold 蒸馏（ACL 2025 ToolRet, 1,252 queries）**：`fam_pred_soft` 干净池 `+4.55pp ***` → 90.8% 污染池 `+7.83pp ***`；`ToolRet-Unseen-627` 上同域零 Gold 蒸馏获干净池 **R@5 `0.6156 (+3.83pp **)` / MRR `0.4671 (+1.53pp *)`**、污染池 **R@5 `0.5949 (+3.19pp **)`**。
- **完整 `2×2×3` 正交端到端干预（`Pooled-400`，5,600/5,600 零缺失）**：`Zero_Skill 62.5%` → **`SkillSight_Rerank_AdaptK (avg K=1.91) 73.8% (+11.3pp ***)`**，直接配对显著优于固定 K=3 `SkillSight_Rerank`（`+3.5pp, p=0.0013 **`），恢复 `Oracle_Gold (75.5%)` 增益的 **86.5%**（`45/52`，`p=0.1671 ns`），且在 `τ ∈ [0.10, 0.40]` 全部 **7/7** 阈值点上稳定高于 `Base_AdaptK`。
- **诚实能力边界**：BigCodeBench 真实 Python `unittest` 沙箱（`n=50`，300/300 零异常）呈现零结果（`Oracle_Gold 48.0% == Zero_Skill 48.0%`），界定标准库文档与非参数专业规则的价值边界。

---

## 仓库结构

```text
.
├── code/                    核心评测、重排、蒸馏、端到端与外部效度脚本（含 paths_cfg.py）
│   ├── external_toolret/    ToolRet 外部效度与同域蒸馏脚本
│   ├── patches/             V100 兼容补丁（FP16 + mem-efficient SDPA）
│   └── pilot/               抽样、BM25、基础诊断与标注导出脚本
├── docs/                    00_INDEX 索引、05–11 报告（含 08 唯一口径表、10 全流程总览与 11 文档审计）、毕设正稿与实验摘要
├── results/                 全套 CSV 统计产出与显著性检验表
├── data/                    分层抽样清单与人工核验标注表（不含私有密钥）
├── demo/                    零依赖交互式重排与端到端对比 Web Demo
├── scripts/                 一键复现脚本 reproduce_main_tables.py 与训练/同步脚本
├── tests/                   12 项核心单元测试（test_metrics_and_rerank.py）
├── requirements.txt         Python 依赖清单
└── README.md
```

---

## 快速验证与复现

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行 12 项核心单元测试（无需 GPU 或 API Key）
python -m unittest discover -s tests -v

# 3. 如有 SRA-Bench 数据集，可通过环境变量指定路径并一键复现主表
# export SRA_BENCH_ROOT=/path/to/SR-Agents-main
python scripts/reproduce_main_tables.py --skip-slow

# 4. 启动零依赖交互式对比 Demo
python demo/server.py
```

### 计算环境说明

- **本地评测**：Python 3.9+（CPU，全套离线重排与显著性复现约 5 分钟）
- **V100 训练与编码**：4× Tesla V100-SXM2-32GB（SM 7.0），PyTorch 2.6 + CUDA 12.4，FP16 推理 + mem-efficient SDPA；基座编码器 `Qwen/Qwen3-Embedding-0.6B`（`max_seq_length=8192`），蒸馏学生重排器 `BAAI/bge-reranker-base` 与 `BAAI/bge-reranker-v2-m3`。
