# exp5（StackCube BC-25 無 demo）：不預先塞入 demo 時，IBRL soft 完全崩潰，LQBC 與 E1 仍能學會

> 狀態：✅ 完成（2026-12-15 18:58，3 組 × 2 seeds × 3M 步，6/6 完成）。計畫：[`roadmap/exp5_bc_teacher_qfilter.md`](../../../roadmap/exp5_bc_teacher_qfilter.md)。
> 重畫：`bash scripts/run_maniskill_compare.sh results --root /tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp5-stackcube-bc25-nodemo --seeds 0,1 --out results/exp5/stackcube_bc25_nodemo --title "StackCube-v1 (Sparse) — BC-25 Teacher, NO Preloaded Demos (2 seeds × 3M)" --teacher-success 0.2285 --teacher-label "BC-25 teacher"`

![StackCube BC-25 no-demo](fig_compare.png)

## 問題

在 `StackCube-v1`（sparse）使用弱 BC 老師（`stackcube_bc25.pt`，22.9% end-of-episode 成功率）時，如果**不把 200 條 demo 預先塞入 replay buffer**（`--no-demos`），IBRL soft、E1 與 Live Q-filter BC 的表現如何變化？先前預載 demo 時 IBRL soft 大幅領先（0.953），這項優勢是否依賴 replay buffer 中的預載 demo？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`（`mani_skill==3.0.0b21`），state 48 維，`pd_ee_delta_pos`（4 維），sparse reward，episode 長度 50 步 |
| 老師 | `teachers/stackcube_bc25.pt`（凍結的 3×1024 IBRL-recipe BC 老師，確定性、執行時不加雜訊；本機 `3.0.0b21` 512 eps 驗證：`success_at_end = 22.9%`、`success_once = 29.5%`） |
| 離線資料／Demo | **無**（`--no-demos`，replay buffer 不預載任何 demo） |
| 步數 | 3,000,000 env steps |
| Seeds | 2 seeds（`0, 1`） |
| 環境數 | 256 並行訓練環境（`ignore_terminations=True`） |
| 學習器 | TD3（twin critic 256×256 + LayerNorm，γ = 0.9，lr = 3e-4，UTD = 0.125，batch = 256，buffer = 1M） |
| 探索 | 高斯雜訊 σ = 0.15 ＋ 20% 均勻隨機動作（所有組相同） |
| 評估 | 每 50k 步、128 episodes（只用學生、確定性、無老師；主指標為最後一步成功率 `eval/success_rate`） |

## 組別

| 組 | 誰執行／怎麼用老師 | 角色 |
|---|---|---|
| **`e1`**（EMA linear） | 每步以 $p = 0.6(1 - \bar s)$ 由老師執行，否則學生；每 5 回合 1 次 probe 更新 EMA；TD target 只用學生。$N^Q = N^T$ | 實驗組 |
| **`lqbc`**（Live Q-filter BC） | 永遠由學生執行；每個到過的狀態都詢問老師拿標籤，於 actor 更新時以 $Q(s, a^T) > Q(s, \pi(s))$ 過濾 BC（$\lambda_1 = \lambda_2 = 1$）。$N^Q = 3.0\text{M}$ | Q-filter 對照組 |
| **`ibrl_soft`**（IBRL soft, $T=0.2$） | 以 $\sigma((Q(s, a^T) - Q(s, a^L))/0.2)$ 機率交給老師執行，TD target 亦以同規則向老師 bootstrap。$N^Q =$ 每步執行詢問 ＋ 每列 critic 更新 | Q-filter 對照組 |

## 結果

彙總表（mean ± sample SD，n = 2 seeds；自動產生的原表見 [`results.md`](results.md)）：

| 組 | Seeds | 曲線平均（Average） | 最後 5 次評估（Last 5） | 到達 0.5 步數（M） | 老師執行步數 $N^T$（M） | 執行／BC 老師詢問（M） |
|---|---:|---:|---:|---:|---:|---:|
| **`lqbc`** | 2 | **0.390 ± 0.028** | **0.760 ± 0.010** | **1.98 ± 0.04** | 0.00 ± 0.00 | 3.00 ± 0.00 |
| **`e1`** | 2 | 0.124 ± 0.030 | 0.514 ± 0.133 | 2.88 ± 0.18 | 1.36 ± 0.03 | 1.36 ± 0.03 |
| **`ibrl_soft`** | 2 | 0.000 ± 0.000 | 0.001 ± 0.001 | —（0/2） | 1.50 ± 0.00 | 3.00 ± 0.00（＋ bootstrap） |

各 seed 明細：

| 組 | Seed | Curve Avg | Final (Last 5) | Steps to 0.5 (M) | $N^T$ (M) |
|---|---:|---:|---:|---:|---:|
| `lqbc` | 0 | 0.410 | 0.767 | 1.95 | 0.00 |
| `lqbc` | 1 | 0.371 | 0.753 | 2.00 | 0.00 |
| `e1` | 0 | 0.103 | 0.420 | —（> 3.00） | 1.38 |
| `e1` | 1 | 0.145 | 0.608 | 2.75 | 1.34 |
| `ibrl_soft` | 0 | 0.000 | 0.000 | — | 1.50 |
| `ibrl_soft` | 1 | 0.000 | 0.002 | — | 1.50 |

與**預載 200 條 demo** 同老師實驗（[`../stackcube_bc25/summary.md`](../stackcube_bc25/summary.md)，4 seeds × 5M）之對照：

| 組 | 有 200 demo（4 seeds，5M Last 5） | 無 demo（2 seeds，3M Last 5） | 變化 |
|---|---:|---:|---|
| `ibrl_soft` | **0.953 ± 0.003** | **0.001 ± 0.001** | 完全崩潰（老師比例卡在 50%） |
| `lqbc` | 0.842 ± 0.017 | **0.760 ± 0.010** | 仍穩定學會，成為無 demo 下最強組 |
| `e1` | 0.809 ± 0.025 | 0.514 ± 0.133 | 起步變慢，但 1.7M 後快速爬升（3M 時仍上升中） |

## 判讀

依 `roadmap/exp5_bc_teacher_qfilter.md` §5（到達門檻 $\theta = 0.6$，註：本子實驗僅跑 2 seeds，判讀為初步結果）：

- **`e1` vs `ibrl_soft`：** **`e1` 贏** — 2/2 seeds `L5(e1) - L5(ibrl_soft) >= 0.42`（平均曲線差 `+0.124`），且 `e1` 的老師執行步數與總詢問量皆遠低於 `ibrl_soft`。
- **`lqbc` vs `e1`：** **`lqbc` 贏**（以環境步數計）— 2/2 seeds `L5(lqbc) - L5(e1) >= 0.14`；但 `lqbc` 查詢老師 3.00M 次（為 `e1` 1.36M 次的 **2.2×**）。
- **H3（弱老師下 `e1` 相對 `ibrl_soft` 更有利）：** 在無 demo 設定下強烈成立（`ibrl_soft` 崩潰而 `e1` 學會）；但在預載 200 demo 時不成立（`ibrl_soft` 0.953 贏 `e1` 0.809）。

## 結論

1. **IBRL soft 在 StackCube BC-25 上的強勢高度依賴「預先塞入 200 條 demo」**：拿掉預載 demo 後，`ibrl_soft` 在 2/2 seeds 上完全失敗（`0.001 ± 0.001`），老師執行比例全程停在 50.0%。
2. **無 demo 時，`lqbc` 與 `e1` 仍能有效利用 22.9% 的弱 BC 老師**：`lqbc` 在 3M 步達到 `0.760 ± 0.010`（但每步都問老師，總查詢 3.00M）；`e1` 在約 1.7M 步突破後快速上升至 `0.514 ± 0.133`（3M 時仍在上升，老師查詢僅 1.36M）。
3. **推測（尚未以消融驗證）**：無 demo 且 sparse 獎勵下，critic 初期為 $Q \approx 0$，導致 IBRL soft 的執行機率 $\sigma((Q_T - Q_L)/0.2) \approx 0.5$ 退化成 50% 隨機穿插；而 `e1` 在非 probe 回合有 60% 老師執行比例、加上偶發成功累積後開始拉開，`lqbc` 則靠密集 BC 標籤在 critic 準確前就先拉起 actor。

## 限制

- **僅 2 seeds（`0, 1`）**：符合快速驗證用途，但統計力低於正式的 3–4 seeds。
- **步數截斷於 3M**：`e1` 在 3M 步時曲線仍呈明顯上升趨勢，尚未收斂到平台；若延長至 5M，與 `lqbc` 的最終差距可能縮小（推測）。
- **缺少 `lqbc-noQ` 與 `jsrl_curriculum` 對照**：本子實驗聚焦比較預載 demo 對 `ibrl_soft`／`e1`／`lqbc` 的影響。
- **原始資料位置（run root）：** `/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp5-stackcube-bc25-nodemo`（W&B：`Brasil_volleyball/RL-finalproject`，group `exp5-stackcube-bc25-nodemo-b21`）。
