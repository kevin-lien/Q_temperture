# exp_002：PegInsertionSide-v1 下的統一 SAC 黑盒老師比較（Hard/Soft LQBC vs. E1 / JSRL / TGRL）

> 狀態：✅ 完成（2026-12-18 15:47，20/20 runs 全部完成、無 NaN）。計畫：[`roadmap/exp_002_peginsertionside.md`](../roadmap/exp_002_peginsertionside.md)。
> 重畫：`bash scripts/run_exp_002.sh plot`

![exp_002](fig_exp_002.png)

## 問題

在更高難度、8 維關節控制、長步長（$H=100$）的稀疏獎勵 `PegInsertionSide-v1` 上，以零預載 demo 與弱黑盒 BC 老師 `peg_bc25.pt`（26.4% 記錄值 / 27.1% 本機 GPU 驗證），在與 `exp6` / `exp_001` 完全一致的 **SAC 骨幹與超參數**下，比較 5 種黑盒老師方法（`soft_lqbc`、`lqbc`、`e1`、`jsrl`、`tgrl`）的學習速度（AUC）、最終成功率（last-5）與跨 seed 穩定性。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `PegInsertionSide-v1`（`3.0.0b21`），`sparse` 獎勵，`pd_joint_delta_pos`（43 維 state、8 維 action），$H=100$，`ignore_terminations=True` |
| 老師 | `teachers/peginsertionside/peg_bc25.pt`（26.4% 記錄值；本機 GPU 512 eps `seed=90000` 驗證 27.1% end / 29.3% once）；確定性黑盒查詢 |
| 離線資料（預載 demo） | 無（zero-demo） |
| 步數與環境數 | `max_steps = 4,000,000`（`soft_lqbc_s0` 與 `lqbc_s0` 原跑 5M，統一截斷至 4.0M 公平比較），`num_envs = 256` |
| Seeds | 4 seeds（`0, 1, 2, 3`） |
| 學習器 | 統一 SAC 骨幹：`TanhGaussianActor`（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm `TwinCritic`（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-8.0`）、`backup_entropy=False` |
| 探索 | SAC 隨機採樣（前 10k 步均勻隨機）；`e1` 與 `jsrl` 依各自排程由老師執行部分步數 |
| 評估 | 每 50k 步評估 128 episodes（純學生確定性均值 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`） |

## 組別

| 組別 | 老師執行 | 關鍵超參數 | 角色 | Runs |
|---|---|---|---|---|
| `soft_lqbc` | 0% | `T=0.3`, `lambda2=1.0` | 實驗組（Soft Q-filter BC，ours） | 4 |
| `lqbc` | 0% | `lambda2=1.0` | 實驗組（Hard Q-filter BC，ours） | 4 |
| `e1` | 自適應 | `p0=0.6`, `probe_every=5`, `ema_alpha=0.02` | 執行排程基線（EMA） | 4 |
| `jsrl` | 前綴遞減 | `max_horizon=100`, `step=10`, `window=20`, `tol=0.1` | 執行排程基線（JSRL-Curriculum） | 4 |
| `tgrl` | 0% | `coef_init=1.0`, `coef_step=0.01`, `coef_max=2.0` | 全域自適應 BC 基線（ICML'23） | 4 |

## 結果

完整數值表見 [`results.md`](results.md) 與 [`results.json`](results.json)。所有指標為 4 seeds（0–4M 步）之 `mean ± sample SD`。

| 組別 | 成功啟動 (last-5 ≥ 0.5) | 曲線平均 AUC | 最終成功率 (last-5) | 老師執行總步數 | 各 seed last-5 |
|---|---|---|---|---|---|
| `jsrl` (Curriculum) | 4/4 | **`0.664 ± 0.033`** (n=4) | `0.952 ± 0.022` (n=4) | `0.44M` | `0.961, 0.973, 0.953, 0.922` |
| **`soft_lqbc` (`T=0.3`, ours)** | **4/4** | **`0.525 ± 0.067`** (n=4) | **`0.957 ± 0.007`** (n=4) | **`0.00M`** | `0.956, 0.948, 0.963, 0.963` |
| `e1` (EMA) | 4/4 | `0.496 ± 0.054` (n=4) | `0.961 ± 0.027` (n=4) | `0.81M` | `0.986, 0.930, 0.980, 0.948` |
| `lqbc` (Hard, ours) | 3/4 | `0.271 ± 0.215` (n=4) | `0.741 ± 0.407` (n=4) | `0.00M` | `0.131, 0.963, 0.912, 0.958` |
| `tgrl` (ICML'23) | 0/4 | `0.000 ± 0.000` (n=4) | `0.000 ± 0.000` (n=4) | `0.00M` | `0.000, 0.000, 0.000, 0.000` |

### 同 seed 配對差

| 配對（A − B） | AUC 差值 | AUC A 勝出 | Last-5 差值 | Last-5 A 勝出 |
|---|---|---|---|---|
| `soft_lqbc − lqbc` | **`+0.254`** | **3/4** | **`+0.216`** | **3/4** |
| `soft_lqbc − tgrl` | **`+0.525`** | **4/4** | **`+0.957`** | **4/4** |
| `soft_lqbc − e1` | `+0.029` | 2/4 | `-0.004` | 2/4 |
| `soft_lqbc − jsrl` | `-0.139` | 0/4 | `+0.005` | 2/4 |
| `jsrl − e1` | **`+0.168`** | **4/4** | `-0.009` | 1/4 |

## 判讀（依 `roadmap/exp_002_peginsertionside.md` §4 事先定好的標準）

1. **超越老師（last-5 ≥ `0.314` 且 ≥ 3/4 seeds 超過 `0.264`）**：
   - **`soft_lqbc`、`lqbc`、`e1`、`jsrl` 皆成立**（`soft_lqbc` `0.957`、`e1` `0.961`、`jsrl` `0.952` 皆為 4/4 seeds 大幅超越老師 26.4%；`lqbc` `0.741` 為 3/4 seeds 超越）。
   - **`tgrl` 不成立**（`0.000`，0/4）。
2. **兩兩勝負（差值 ≥ `0.03` 且 ≥ 3/4 seeds 同向勝出）**：
   - **`soft_lqbc` 勝過 `lqbc`**（AUC `+0.254`、3/4；last-5 `+0.216`、3/4）。
   - **`soft_lqbc` 勝過 `tgrl`**（AUC `+0.525`、4/4；last-5 `+0.957`、4/4）。
   - **`soft_lqbc` 與 `e1` 相當**（AUC `+0.029`、2/4；last-5 `-0.004`、2/4），但 `soft_lqbc` **完全不需老師執行動作**（`0.00M` vs `0.81M`）。
   - **`jsrl` 在 AUC 上勝過 `soft_lqbc`**（`+0.139`、4/4）與 `e1`（`+0.168`、4/4）；但 **最終成功率（last-5）三者相當**（`soft_lqbc` `0.957 ± 0.007`、`e1` `0.961 ± 0.027`、`jsrl` `0.952 ± 0.022`）。
3. **穩定性**：
   - `soft_lqbc`、`jsrl`、`e1` 皆達 **4/4** 成功啟動，其中 **`soft_lqbc` 的最終 SD 最低（`± 0.007`）**；`lqbc` 仍有 1/4 seed 啟動緩慢／失敗（`s0 = 0.131`），與 `StackCube-v1` 的雙峰啟動現象一致。

## 結論

1. **跨任務高度一致**：在 8 維關節控制、$H=100$ 的 `PegInsertionSide-v1`（`peg_bc25` 26.4%）上，`exp6` / `exp_001` 的核心結論完全重現：
   - 在 **0% 老師執行（$N^T=0$）** 族群中，**`soft_lqbc` 全面稱霸**：4/4 seeds 穩定收斂至 **`0.957 ± 0.007`**，AUC 領先 `lqbc` `+0.254`、領先 `tgrl` `+0.525`。
   - 與 **允許老師執行（$N^T>0$）** 的基線相比，`soft_lqbc` 以 `0%` 老師執行在 AUC 與最終表現上打平 `e1`（`0.81M` 老師步數），並在最終成功率上追平 `jsrl`（`0.957` vs `0.952`）；`jsrl` 憑藉前期連貫前綴執行（`0.44M` 老師步數）在 AUC 上領先（`0.664` vs `0.525`）。
2. **`tgrl` 在 `PegInsertionSide-v1` 完全失效（0/4）**：推測因為 `actor_aux` 佔用 50% 訓練環境且 $Q^{\text{BC}}$ 在 $H=100$、8 維動作下尺度過大，壓過尚未啟動的稀疏獎勵訊號（此點屬推測，尚未進一步消融）。

## 限制

- 每組 4 seeds；未另外跑純 `sac` 無老師組（參考 `exp6` 與 `tgrl` 零啟動表現，稀疏 `PegInsertionSide-v1` 無老師下預期接近 0%）。
- `soft_lqbc` 直接沿用 `StackCube-v1` 鎖定的 `T=0.3`、`lambda2=1.0`，未針對 `PegInsertionSide-v1` 重新校準溫度或提高 `lambda2`。

原始 run 資料位置：`runs/tmp2/exp_002/main/`（先前中止的 `peg_bc50` 試跑封存於 `runs/tmp2/exp_002_bc50_halted/`）。
