# exp_final_3b：soft LQBC vs RL + BC（不加 Q-filter），λ 掃描

> 狀態：🔄 執行中（2026-12-19 21:21 起，與 exp_final_3a_ii 同一條 chain：`bash scripts/run_exp_final.sh run`，狀態檔 `runs/tmp2/exp_final/status`）。使用者確認（2026-12-19）照計畫，選配的 shuffled 對照組一起跑（排在主要 run 之後）。
> 本機老師驗證（21:21，512 集）：`n75` 0.123（存的值 0.150）、`n200` 0.441（0.488）。
> **變更（22:30，使用者）**：加跑 **PegInsertionSide**（§9），同樣 3 seeds；順序：StackCube seed 0 → Peg seed 0 → 兩個任務的 seed 1 → seed 2 → 選配。（已由變更 4 取代）
> **變更 4（23:05，使用者）**：先交差，**StackCube 先跑完 3 seeds，Peg 放後面**。新順序：StackCube 主要 run（seed 0 → 1 → 2）→ StackCube 選配 → Peg 主要 run（seed 0 → 1 → 2）→ Peg 選配。只換了排程器，正在跑的 run 和兩個新老師的訓練（rl47、peg_rl46）都沒停。Peg smoke 已在換排程前跑完，判定在背景做，Peg 的 run 要等它通過才開始。預估：StackCube 全部（含選配）約 12-20 傍晚，Peg 約 12-22。
> 對應 12/19 筆記 3.b：「soft LQBC vs RL + BC loss（without Q-filter）：兩個對老師依賴程度不同的設定下掃 λ_bc；預期 soft LQBC 受 λ 影響較小，no-Q-filter 的最佳 λ 在一個設定好、在另一個設定不一定」。
> 規則：`AGENTS.md`、`CLAUDE.md`。成果放 `results/exp_final_3b/`；原始 run 放 `runs/tmp2/exp_final_3b/`（不進 git）。
> 設定完全沿用 `exp6` / `exp_001` 的 StackCube 設定（[`results/exp6/summary.md`](../results/exp6/summary.md)），只改 λ₂ 和組別。

---

## 1. 問題與假設

**問題**：RL + BC 的 BC 項，加上 soft Q-filter 權重後，是否讓「BC 該多強（λ）」**比較不需要按老師調**？

兩個設定 = 同一個任務、同一套學習器，只換老師強度，所以「對老師的依賴程度」是唯一的差別：
- **弱老師 BC `n75`（15.0%）**：學生最後約 93%，遠超老師，BC 太強會把學生拉回老師。依賴程度應該低。
- **強老師 BC `n200`（48.8%）**：老師接近一半成功，BC 強一點也不太傷，而且能加速。依賴程度應該高。

事先寫好的假設（跑完不改；原因都是推測）：

| 代號 | 假設 |
|---|---|
| H1（const 需要按老師調 λ） | `const_bc` 的最佳 λ₂ 在兩位老師下不同；或用一位老師的最佳 λ₂ 去跑另一位，AUC 比該老師自己的最佳值低 ≥ 0.05 |
| H2（soft 對 λ 不敏感） | 兩位老師下，`soft_lqbc` 在 λ₂ 網格上的 AUC 全距（最大 − 最小）都比 `const_bc` 小至少 0.05 |
| H3（soft 換老師不用重調） | `soft_lqbc` 的換老師損失（定義見 §6）比 `const_bc` 小 |
| H4（機制，描述性） | λ₂ 越大，`soft_lqbc` 的平均 BC 權重 mean σ(ΔQ/T) 越小，也就是會自己「放手」 |

H2 的預期機制（推測）：
- `const_bc` 的權重固定。λ 大時，學生被綁在老師附近，弱老師下會卡住。
- `soft_lqbc` 的學生一旦比老師好，ΔQ < 0，權重就自己變小，所以 λ 大時傷害較小。

反方向的風險：λ 很大時，學生的動作幾乎等於老師的動作，ΔQ ≈ 0，權重停在 0.5，soft 就放不了手。H4 就是用來看是哪一種。

---

## 2. 老師（兩位，都已存在 repo）

| 代號 | 檔案 | 怎麼來的 | 最後一步成功率 | 曾經成功 |
|---|---|---|---|---|
| **BC `n75`（弱）** | `teachers/exp5_demo_count/stackcube_n75.pt` | 官方 StackCube-v1 `rl` demo 的前 75 條成功 episode，用 IBRL 的 BC recipe 訓練（3×1024 MLP、ReLU、tanh、dropout 0.5、Adam lr 1e-4、batch 256、200k 步），取 512 集驗證最高的快照（第 150k 步）。見 `roadmap/exp5_demo_count.md` §3 | **15.0%** | 19.7% |
| **BC `n200`（強）** | `teachers/exp5_demo_count/stackcube_n200.pt` | 同上，用前 200 條 demo，取第 150k 步的快照 | **48.8%** | 57.0% |

- 成功率都是 512 episodes、eval seed 90000 驗證。
- 使用方式：凍結、確定性、不加雜訊，只查詢、不執行（老師執行 0%）。

**為什麼不用 `n50`（6.6%）**：
- `n50` 下 `soft_lqbc` 在 λ₂ = 1 時就不穩定：exp6 有 1/4 seed 沒學起來（0.324 ± 0.220），EXP_J1 本機 2 個 seed 是 0.454 和 0.007。
- 3 個 seed 裡只要一個沒學起來，全距就由「有沒有學起來」決定，看不出 λ 的效果。
- `n75` 和 `n200` 在 exp6 都是 4/4 seed 學起來（AUC SD 0.048、0.040），雜訊夠小。

---

## 3. 設定（沿用 exp6，一字不改）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`，H = 50，256 個平行環境，`ignore_terminations=True` |
| 離線資料 | 無（zero-demo） |
| 步數 | 3,000,000 |
| 學習器 | SAC：actor 256×256（`log_std_init=-2.0`，`log_std_max=-1.6`），twin LayerNorm critic 256×256，γ 0.99，τ 0.005，lr 3e-4，UTD 0.125，batch 256，BC batch 128，label buffer 1M，自動 α（初始 0.05，target entropy −4），`backup_entropy=False` |
| 評估 | 每 50k 步 128 episodes，只用學生的確定性均值 μ(s)；主指標 `eval/success_rate`（最後一步成功） |
| Seeds | 0、1、2 |
| 運算 | 只用 GPU 1，`taskset -c 0-9`，與其他實驗共用 3 個 slot，seed-major 排隊，detached |

---

## 4. 組別（2 方法 × 5 λ₂ × 2 老師 × 3 seeds = 60 runs）

| 組別 | 角色 | Actor 目標 | Worker / 參數 |
|---|---|---|---|
| `soft_lqbc` | **實驗組（ours）** | SAC + λ₂ · mean σ(ΔQ/T) ‖μ(s) − aᵀ‖²，T = 0.3 | `exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 λ₂` |
| `const_bc` | **對照組（RL + BC，不加 Q-filter）** | SAC + λ₂ · 0.33 · ‖μ(s) − aᵀ‖²（權重固定 0.33 = soft 在 exp6 的平均權重） | `exp6_sac_lqbc.py --arm const_bc --bc-const-weight 0.33 --lambda2 λ₂` |
| `sac` | 下限（λ = 0） | SAC | 沿用 exp6（4/4 seeds 全為 0），不重跑 |

- **λ₂ 網格**：{0.1, 0.3, 1, 3, 10}，以 √10 為間隔，跨兩個數量級。
- 兩組共用同一個 λ₂，**有效 BC 係數**不同：
  - `const_bc` 固定為 0.33·λ₂；
  - `soft_lqbc` 是 λ₂·mean σ(ΔQ/T)，前期約 0.5·λ₂，後期約 0.2·λ₂。
  - 圖上兩種 x 軸都畫，避免「只是尺度不同」的質疑。
- λ₂ = 1 的 `soft_lqbc` 在 exp6 已有數據（seed 0–3）。但程式碼自 exp6 之後有改動，EXP_J1 也顯示跨機器數字會差，所以**本機重跑**；exp6 的值只用來檢查是否一致。
- 溫度 T 固定 0.3，不掃。exp6 Stage 1 在 `n100` 上 T = 0.3 / 0.8 的 AUC 是 0.701 / 0.714，可在限制裡引用；若審稿需要再補 T 掃描。
- 選配（+6 runs，約 1.1 小時）：**shuffled-weight 對照組**（λ₂ = 1，兩位老師 × 3 seeds）。把 soft 權重在同一個 batch 內隨機打亂：每一步的平均權重和隨時間的變化都保留，只破壞「哪個 state 拿多少權重」。用來回答筆記 2「soft Q-filter 怎麼幫上忙」。需要新增約 10 行程式與一個 CPU 測試。

---

## 5. 圖與表（`results/exp_final_3b/`）

- `fig_exp_final_3b.png`（主圖，回答 3.b）：
  - 兩欄 = `n75`、`n200`；
  - x = λ₂（log 軸），y = AUC；
  - 兩條線 = `soft_lqbc`、`const_bc`，每點為 3 個 seed 的平均 ± sample SD；
  - `sac`（λ = 0）畫成水平虛線；
  - 第二列同樣的圖，y = last-5；
  - 標題「Mean ± sample SD | X of Y runs complete」。
- `fig_exp_final_3b_weight.png`（H4）：x = λ₂，y = `soft_lqbc` 的平均 BC 權重（全程平均與後期 2–3M 平均），兩條線 = 兩位老師。
- `fig_exp_final_3b_curves.png`（附錄）：每個 λ₂ 的學習曲線。
- `results.md` / `results.json`：
  - 每個 run 的 AUC、last-5、平均 BC 權重；
  - 全距、最佳 λ、換老師損失；
  - §6 每一條判準的判定結果。

---

## 6. 判讀標準（事先定好，跑完不改）

符號：A_m,t(λ) = 方法 m、老師 t、λ₂ = λ 時 3 個 seed 的平均 AUC。λ*_m,t = argmax_λ A_m,t(λ)。t′ 是另一位老師。

| 量 | 定義 |
|---|---|
| 全距 R_m,t | max_λ A_m,t(λ) − min_λ A_m,t(λ) |
| 換老師損失 L_m,t | A_m,t(λ*_m,t) − A_m,t(λ*_m,t′)：用另一位老師的最佳 λ 時，比自己的最佳值少多少 |
| 共用 λ 損失 C_m | min over λ 的 max over t 的 [A_m,t(λ*_m,t) − A_m,t(λ)]：只准選一個 λ 給兩位老師時，最差情況少多少 |

1. **H1 成立**：λ*_const,n75 ≠ λ*_const,n200，**或** max_t L_const,t ≥ 0.05。
2. **H2 成立**：R_soft,t ≤ R_const,t − 0.05，**兩位老師都要成立**。只有一位成立記為「部分成立」。
3. **H3 成立**：C_soft ≤ C_const − 0.03。
4. **H4**：只描述。λ₂ 從 0.1 到 10，`soft_lqbc` 後期平均權重的 Spearman ρ ≤ −0.8 記為「會自己放手」，ρ ≥ −0.2 記為「不會」，中間記為「不明確」。
5. 每個 λ 下 soft vs const 的逐點勝負，用 exp_001 的規則（AUC 平均差 ≥ 0.03 且 3 個 seed 中至少 2 個同向），列表報告，不作為主結論。
6. 所有 last-5 版本同樣計算，作為次要結果。

---

## 7. 預期與風險（推測，寫在前面避免事後解讀）

- **預期圖形**：
  - `const_bc` 在 `n75` 呈倒 U，峰值在 λ₂ 0.3–1，λ₂ = 10 時明顯掉下來（被綁在 15% 的老師附近）；
  - `const_bc` 在 `n200` 的峰值往右移到 1–3；
  - `soft_lqbc` 在兩位老師下都比較平。
- **小 λ 那一側可能兩者都失敗**：`n75` 下 SAC 單獨是 0。λ₂ = 0.1 時，`const_bc` 的有效係數只有 0.033，soft 前期約 0.05，可能都學不起來。這會讓兩者的全距都變大，對 H2 不利。這是 λ 網格本身的性質，**不改網格**。
- **soft 可能放不了手**（§1 的反方向風險）：若 H4 顯示權重不隨 λ 下降，H2 很可能不成立。到時結論會是「Q-filter 主要貢獻在前期暖啟動」，對應筆記 2 的解釋。
- 已知的反例：AntMaze n100 上 λ₂ = 1 時 `const_bc` 0.601 > `soft_lqbc` 0.468（EXP_M1-b）。本實驗不在 AntMaze 跑，這一點寫進限制。
- 3 個 seed 檢定力有限。H2 的 0.05 門檻約等於 exp6 中 soft AUC 的 1 個 SD。

---

## 8. 步驟與時間

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S1 CPU 測試 | launcher + 結果腳本的 CPU 測試（隱藏 GPU）；選配的 shuffled 對照組要加單元測試 | 全部通過 |
| S2 Smoke | `soft_lqbc`、`const_bc` × `n75` × λ₂ = 10 × seed 0 × 60k 步（最極端的設定） | 2/2 完成、至少 2 次評估、無 NaN、有 `bc/soft_weight_mean` |
| S3 正式 | 60 runs × 3M，seed-major | 60/60 完成、無 NaN |
| S4 結果 | 自動產生圖表；`summary.md` + README 段落 | 依 §6 判讀 |

- 時間：60 runs ÷ 3 slots × 33 分鐘 ≈ **11 小時**（選配 +1.1 小時）。
- **和 exp_final_3a_ii 一起跑**：主要 84 runs + 選配 10 runs = 94 runs，約 **17.5 小時**。排隊順序：
  - 兩個實驗的 seed 0（3a_ii 8 個 + 3b 20 個）→ seed 1 → seed 2 → 選配；
  - RL-47 的 run 等新老師訓練好才插回佇列。
  - shuffled 對照組的 arm 名稱是 `soft_shuffle`（`exp6_sac_lqbc.py`），有 CPU 單元測試。

---

## 9. PegInsertionSide（2026-12-19 22:30 使用者追加）

設定沿用 `exp_002`：
- `PegInsertionSide-v1`，sparse，`pd_joint_delta_pos`，H = 100，256 envs，zero-demo；
- SAC（target entropy −8），**4M 步**，每 50k 步評估 128 集。

| 代號 | 檔案 | 怎麼來的 | 成功率（存的值） |
|---|---|---|---|
| **Peg BC-25（弱）** | `teachers/peginsertionside/peg_bc25.pt` | 用 900 條 demo 以 IBRL BC recipe 訓練，取第 80k 步的快照（exp_002 的 BC 老師） | 26.4%（exp_002 本機驗證 27.1%） |
| **Peg BC-50（強）** | `teachers/peginsertionside/peg_bc50.pt` | 同一組 demo、同一個訓練，取第 280k 步的快照 | 45.9% |

- 組別、λ₂ 網格、seeds、判讀標準同 §4、§6（n75 → BC-25，n200 → BC-50）。λ = 0 下限用 exp_002 的純 SAC（4/4 seeds 皆 0）。
- 和 StackCube 的差別：兩位老師強度差距較小（26% vs 46%，StackCube 是 15% vs 49%），而且是同一組 demo 的早期／後期快照。H1 是否成立可能因此較難看出（推測），寫在這裡避免事後解讀。
- 選配：shuffled 對照組（λ₂ = 1，2 位老師 × 3 seeds）。
- 成果：`results/exp_final_3b/peginsertion/`；StackCube 的成果改放 `results/exp_final_3b/stackcube/`。
- 時間：60 + 6 runs × 約 75 分鐘 ÷ 3 ≈ **27 小時**。
- **全部（兩個任務、兩個實驗）**：約 190 runs，估計 **約 55 小時**（到 12-22 清晨）。兩個任務的 seed 0 估計在 12-20 下午前後完成。
