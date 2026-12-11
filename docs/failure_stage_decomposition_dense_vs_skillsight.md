# Dense vs SkillSight 统一失败分层对照表

采用统一归一化分数尺度（`s_norm ∈ [0,1]`，跨族惩罚 `λ=1.0`，代码可执行性惩罚 `λ=0.05` 仅限 `bigcodebench`），将 SkillSight + 族先验正式并入失败分层体系。

## 全量 5,400 queries

| 检索器 | 层级 | R@10 | ΔR@10 | H@10 | fail@10 | 失败降幅占比 |
|---|---|---:|---:|---:|---:|---:|
| Dense | `0_baseline` | 0.6600 | +0.0000 | 0.7291 | 27.1% | 0.0% |
| Dense | `1a_family_oof` | 0.8049 | +0.1448 | 0.8474 | 15.3% | 43.7% |
| Dense | `2a_family_oof+exec` | 0.8049 | +0.1448 | 0.8474 | 15.3% | 43.7% |
| Dense | `1b_family_oracle` | 0.8119 | +0.1518 | 0.8528 | 14.7% | 45.7% |
| Dense | `2b_family_oracle+exec` | 0.8119 | +0.1518 | 0.8528 | 14.7% | 45.7% |
| SkillSight | `0_baseline` | 0.8609 | +0.0000 | 0.9126 | 8.7% | 0.0% |
| SkillSight | `1a_family_oof` | 0.9082 | +0.0473 | 0.9417 | 5.8% | 33.3% |
| SkillSight | `2a_family_oof+exec` | 0.9082 | +0.0473 | 0.9417 | 5.8% | 33.3% |
| SkillSight | `1b_family_oracle` | 0.9202 | +0.0593 | 0.9493 | 5.1% | 41.9% |
| SkillSight | `2b_family_oracle+exec` | 0.9202 | +0.0593 | 0.9493 | 5.1% | 41.9% |

## BigCodeBench (n=1,140) 含 Top-5 泛化技能占比

| 检索器 | 层级 | R@10 | fail@10 | Top-5 泛化占比 (`exec==0`) |
|---|---|---:|---:|---:|
| Dense | `0_baseline` | 0.5586 | 13.9% | 28.9% |
| Dense | `1a_family_oof` | 0.8022 | 2.0% | 2.4% |
| Dense | `2a_family_oof+exec` | 0.8022 | 2.0% | 2.0% |
| Dense | `1b_family_oracle` | 0.8088 | 2.0% | 3.9% |
| Dense | `2b_family_oracle+exec` | 0.8088 | 2.0% | 3.2% |
| SkillSight | `0_baseline` | 0.7668 | 1.2% | 2.5% |
| SkillSight | `1a_family_oof` | 0.8649 | 0.0% | 0.0% |
| SkillSight | `2a_family_oof+exec` | 0.8649 | 0.0% | 0.0% |
| SkillSight | `1b_family_oracle` | 0.8865 | 0.0% | 0.0% |
| SkillSight | `2b_family_oracle+exec` | 0.8865 | 0.0% | 0.0% |