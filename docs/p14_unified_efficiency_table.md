# P1-4：统一在线延迟、Token 费用与硬件口径对比表

> 所有在线总延迟均**完整计入外部 LLM API 往返耗时（P50 实测）+ 本地 CPU/GPU 计算耗时**；API 费用按轻量 Flash 模型参考单价（\$0.10/1M input + \$0.30/1M output）统一折算为每千条 query 美元成本。
> 实测探针样本：O(1) 画像 `n=18`（P50 `3336 ms`, 均值 `164+161` tok）、成对槽 `n=12`（单次 P50 `2209 ms`, 均值 `577+29` tok）、HyDE `n=598`（P50 `7494 ms`, 均值 `202+385` tok）。

| 方法 | LLM 调用/q | API 耗时 (ms) | 本地计算 (ms) | **在线总延迟 (ms)** | Token/q | 估算 API 费 (\$/1k q) | 硬件依赖 | Unseen SkillSight R@10 / R@1 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 1_Stage1 OOF Domain Prior (`fam_pred_soft`) | 0 | 0.0 | 0.8 | **0.8** | 0 | \$0.000 | CPU only | **0.9194** / 0.6056 |
| 2_O(K=15) Pairwise LLM Slot (sequential / 15-way parallel) | 15 | 33138.9 | 1.0 | **33138.9** | 9091 | \$0.996 | API (15x) + CPU | 见 Holdout-600 / Val-200 |
| 3a_HyDE Dense (1 LLM + Qwen3-0.6B GPU re-encode) | 1 | 7494.4 | 23.8 | **7518.2** | 587 | \$0.136 | API (1x) + 1x V100 | 见 Holdout-600 / Val-200 |
| 3b_Query2doc Dense (1 LLM + Qwen3-0.6B GPU re-encode) | 1 | 7494.4 | 36.9 | **7531.3** | 587 | \$0.136 | API (1x) + 1x V100 | 见 Holdout-600 / Val-200 |
| 3c_Ours O(1) Structured Profile (`func_v3`, NO re-encode) | 1 | 3336.4 | 6.0 | **3342.4** | 325 | \$0.065 | API (1x) + CPU | **0.9328** / 0.6439 |
| 4a_Ours Distilled CE `bge-reranker-base` (278M, 0 LLM) | 0 | 0.0 | 79.4 | **79.4** | 0 | \$0.000 | 1x V100 (FP16) | **0.9361** / 0.6190 |
| 4b_Ours Distilled CE `bge-reranker-v2-m3` (568M, 0 LLM) | 0 | 0.0 | 292.6 | **292.6** | 0 | \$0.000 | 1x V100 (FP16) | **0.9357** / 0.6292 |
| 5_Ours Hybrid (`func_v3` + Distilled CE-base, parallel) | 1 | 3336.4 | 85.4 | **3342.4** | 325 | \$0.065 | API (1x) + 1x V100 | **0.9390** / 0.6460 |