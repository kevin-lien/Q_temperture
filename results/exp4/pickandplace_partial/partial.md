# ⚠️ C1 PickAndPlace — 尚未完成（2026-12-12 21:37 暫停）

只有 seeds 0、1，跑到一半；seed 2 和 A0 沒跑。目標每組 1M 步。

| Arm | seed | step | learner-only (trailing-5) | student+teacher (trailing-5) | N^T | teacher fraction (last eval window) |
|---|---|---|---|---|---|---|
| E1 EMA (ours) | 0 | 520k | 0.87 | 0.90 | 135.2k | 0.04 |
| E1 EMA (ours) | 1 | 530k | 0.96 | 0.94 | 123.5k | 0.07 |
| IBRL soft (T=0.2) | 0 | 405k | 0.61 | 0.61 | 170.3k | 0.40 |
| IBRL soft (T=0.2) | 1 | 410k | 0.96 | 0.98 | 165.2k | 0.31 |
| IBRL hard | 0 | 405k | 0.52 | 0.54 | 117.0k | 0.35 |
| IBRL hard | 1 | 405k | 0.56 | 0.62 | 120.1k | 0.30 |

![partial](fig_partial.png)
