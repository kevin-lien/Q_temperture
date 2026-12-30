# exp_prefill_1：StackCube-v1（RL 15% + BC 12%）— 100k Teacher Prefill + Soft Q-BC

> 狀態：✅ 完成（2026-12-23 21:13，6/6 runs，2 老師 × 3 seeds × 3M 步）。計畫：`roadmap/exp_prefill_1_stackcube.md`。
> 輕量重畫資料：`results/exp_prefill/stackcube/run_data/`（含 6 個 run 的 `metrics.jsonl` 與 `run.json`）。

![exp_prefill_1](fig_prefill_stackcube.png)

## 問題
在簡報主表的 StackCube 兩個設定（RL 15% `stackcube_18pct.pt`、BC 12% `stackcube_n75.pt`）上，先讓老師執行前 `100,000` 步把 $(s, a^T, r, s')$ 預填進 replay buffer（`--teacher-prefill-steps 100000`，計入總步數 3M，之後 0% 老師執行）再跑 Soft Q-BC，能否超越 0% 老師執行的 `const BC`、`Soft Q-BC` 以及 `JSRL`？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（48 維 state、4 維 action），$H=50$，`ignore_terminations=True` |
| 老師 | RL 15%：`teachers/stackcube_18pct.pt`（13.9% end / 47.3% once）；BC 12%：`teachers/exp5_demo_count/stackcube_n75.pt`（15.0% end / 19.7% once） |
| 離線資料（預載 demo） | 無（僅前 100k 線上步由老師預填進 replay buffer，計入 3M 總步數） |
| 步數／Seeds／環境數 | `max_steps = 3,000,000`，3 seeds（`0, 1, 2`），`num_envs = 256` |
| 學習器 | `experiments/exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0 --teacher-prefill-steps 100000`（與 `exp6` / `exp_001` 完全一致） |
| 評估 | 每 50k 步評估 128 episodes（純學生 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`） |

## 組別

| 組別 | 老師執行步數 | 角色 |
|---|---|---|
| `Prefill-100k + Soft Q-BC` | `0.10M`（前 100k 預填，之後 0%） | 實驗組（本實驗 6 runs） |
| `Soft Q-BC` / `const BC` | `0.00M` | 0% 老師執行對照組（簡報主表既有 3-seed 基準） |
| `JSRL` | `0.17M` (RL) / `0.33M` (BC) | 老師執行對照組（簡報主表既有 3-seed 基準） |
| `SAC` | `0.00M` | 無老師下限（`exp6_anchors`） |

## 結果（`n=3` seeds，mean ± SD；詳細見 [results.md](results.md)）

| 設定 | 方法 | 老師執行 | 達標 (last-5 ≥ 0.85) | AUC (mean ± SD) | Last-5 SR (mean ± SD) | 各 seed AUC | 各 seed last-5 |
|---|---|---:|---:|---:|---:|---|---|
| **BC 12%** (`n75`) | **`Prefill-100k + Soft Q-BC`** | `0.10M` | **3/3** | **`0.819 ± 0.012`** | **`0.935 ± 0.016`** | `0.820, 0.830, 0.807` | `0.950, 0.938, 0.919` |
| BC 12%（簡報基準） | `JSRL` | `0.33M` | — | `0.756` | — | — | — |
| BC 12%（簡報基準） | `Soft Q-BC` | `0.00M` | — | `0.695` | — | — | — |
| BC 12%（簡報基準） | `const BC` | `0.00M` | — | `0.672` | — | — | — |
| **RL 15%** (`18pct`) | `Prefill-100k + Soft Q-BC` | `0.10M` | 2/3 | `0.629 ± 0.037` | `0.876 ± 0.031` | `0.594, 0.625, 0.668` | `0.845, 0.875, 0.908` |
| RL 15%（簡報基準） | **`Soft Q-BC`** | `0.00M` | — | **`0.768`** | — | — | — |
| RL 15%（簡報基準） | `const BC` | `0.00M` | — | `0.755` | — | — | — |
| RL 15%（簡報基準） | `JSRL` | `0.17M` | — | `0.665` | — | — | — |

## 判讀（依 `roadmap/exp_prefill_1_stackcube.md` §4 事先定好標準）

1. **BC 12%（`n75`）**：
   - 對比 0% exec（`Soft Q-BC 0.695`、`const BC 0.672`）：**顯著勝出（成立）**，AUC 領先 `+0.124` / `+0.147` 且 3/3 seeds 同向領先（最低 seed `0.807` 仍遠高於基準）。
   - 對比 `JSRL`（`0.756`, `0.33M` 老師步）：**顯著勝出（成立）**，以不到 1/3 的老師執行步數（`0.10M`）領先 `+0.063` AUC 且 3/3 seeds 全面領先。
   - 穩定性：**3/3** 達標（last-5 ≥ `0.85`），SD 僅 `0.012`（AUC）/ `0.016`（last-5）。
2. **RL 15%（`18pct`）**：
   - 對比 0% exec（`Soft Q-BC 0.768`、`const BC 0.755`）：**不成立（明顯落後）**，AUC 落後 `-0.139` / `-0.126`，且 3/3 seeds 皆低於基準。
   - 對比 `JSRL`（`0.665`）：**不成立（略落後 `-0.036`）**。
   - 穩定性：2/3 達標（`s0` last-5 `0.845` 略低於 `0.85`）。

## 結論
100k Teacher Prefill 在 **BC 老師 vs. RL 老師** 上出現強烈分歧：
- **所有 BC 老師全面大爆發**：跨 `n50`（`0.324 → 0.762`）、`n75 / BC 12%`（`0.695 → 0.819`，超越 JSRL `0.756`）、`n200`（`0.734 → 0.835`），100k 預填穩定打破稀疏獎勵冷啟動，成為所有方法中 AUC 最高且方差極低的一組。
- **在 RL 15%（`18pct`）老師上反而退步**（`0.768 → 0.629`）：推測原因是 `stackcube_18pct.pt` 為 dense-reward TD3 訓練出來的早期快照（`success_once = 47.3%` 但 `success_at_end = 13.9%`），其 86% 失敗軌跡會把方塊推離或亂丟，預填進 replay 反而延緩稀疏獎勵下的早期收斂（且原本 0% exec 的 `Soft Q-BC` 在 `18pct` 上 0.5M 就能衝到 `0.60`，不需要 100k 預填）。

## 限制
- 僅 3 seeds（`0, 1, 2`）。
- 關於 RL 15% 退步的成因為「推測」，尚未透過只留成功軌跡或縮短 prefill 步數（例如 20k）驗證。
- 本機無 `exp_final_3b` 原始曲線檔，簡報圖 `results/talk/fig_curves_stackcube.png` 待整合進主繪圖機時以 `results/exp_prefill/stackcube/run_data/` 一併重畫。

原始資料：`runs/tmp2/exp_prefill/stackcube/`（輕量 `metrics.jsonl` + `run.json` 已複製於 `results/exp_prefill/stackcube/run_data/`）。
