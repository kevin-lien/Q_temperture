# EXP_B4 弱老師（30–50%）下的 IBRL soft、TIGER、隨機選擇、E1、Live Q-filter BC：StackCube

2026-12-15 初版；同日依使用者決定定稿（第二版）。狀態：🔄 程式寫好、CPU 測試通過，2026-12-15 開跑（`scripts/run_exp_b4.sh queue`）。

同時：EXP_B3 依使用者要求暫停（2026-12-15 10:34）。q2rl s1、ibrl s2、q2rl s2 用 PID 停掉，沒有續跑用的 checkpoint，要跑只能從頭開始。

## 0. 前情

- **EXP_B2**：老師是 flow BC（step mode 0.62），replay 放 200 條 demo。所有組都在約 0.3–0.4M 步到 0.9。
- **B2 的 CPU 診斷**：IBRL soft 在 92% 的狀態上 p(老師) 落在 0.4–0.6，等於丟硬幣。照 Q 選的 hard 反而比較慢（AUC 0.70 vs 0.77）。
- **§13**（`roadmap_ibrl_compare.md`）：TD target 隨機選 0.28，用 Q 選 0.84（500K，1 個 seed）。這是唯一支持「Q 的選擇有用」的證據。
- **B2 拆解實驗**：RL 寬度 2 × 256 比 2 × 1024 快（AUC 0.86 vs 0.77，3 個 seed）。
- **exp4 C5**（`results/exp4/stackcube_c5/summary.md`）：13.9% 老師、沒有 demo。
  - Live Q-filter BC 0.944
  - E1 0.922
  - IBRL soft 0.902

## 1. 問題與假設

要解的問題：**老師只有 30–50% 成功率、demo 也只有 50 條時，RL 能不能把學生訓練好？**

本實驗問四件事：
1. **Q 的選擇有沒有用**：分開看「用 Q 選誰執行」和「用 Q 選 TD target 用誰的動作」。
2. **E1（我們的方法）在弱老師下和 IBRL soft、Live Q-filter BC 比起來如何？**
3. **TIGER（無預訓練）在弱老師下是否比 IBRL soft 快？**
4. **同樣 50 條 demo、一次只取一個動作時，純 BC 和 flow 差多少？**（老師階段回答）

## 2. 老師（B4-1）

- **資料**：`artifacts/maniskill-stackcube/demos/stackcube_rl_demos50.pt`。這是 200 條裡的前 50 條（依原始編號，2,409 步），全部成功。
- **三個老師**，都是 100K 步、batch 256、AdamW lr 1e-4、EMA 0.999、seed 0：

| 老師 | 結構 | 預測什麼 | 用在哪 |
|---|---|---|---|
| **flow** | 和 B2 相同（state encoder ＋ 1D UNet flow head） | 20 步 chunk | **RL 的 7 組都用它** |
| **純 BC（mlp）** | MLP 3 × 256，LayerNorm、ReLU、tanh；MSE | 單一動作 | 和 flow 比較 |
| **純 BC chunk（mlp_chunk）** | 同上 | 20 步 chunk | 和 flow 比較；需要時 TIGER 也能用 |

- **評估方式**：一律每一步呼叫一次老師、只取第一個動作（step mode）。成功率看 `success_at_end`，eval seed 20000。
- **挑選規則**：
  1. 每 5K 步存一次 EMA checkpoint，每個老師 20 個。
  2. 最後一個 checkpoint 跑 512 個 episode；落在 0.30–0.50 就直接用。
  3. 不在範圍內：往前每個 checkpoint 跑 128 個 episode，挑落在範圍內、步數最多的那一個，再用 512 個 episode 確認。結果寫進狀態檔，回報使用者。
  4. flow 沒有任何 checkpoint 在範圍內：整條鏈停下，回報使用者。下一步改用其他 demo 數量。
- **檔案位置**：
  - 訓練過程：`runs/tmp2/EXP_B4/teacher/{flow,mlp,mlp_chunk}/`，裡面有 `ckpt_s*.pt`、`ckpt_eval.json`、`bc_eval.json`。
  - 選定的老師：`teachers/stackcube_{flow,mlp,mlpchunk}bc_demos50_pXX.pt` ＋ 同名 `.json`（XX = 成功率 %）。
  - flow 另外用 chunk mode 跑 512 個 episode，用 Eq. 5 算出 TIGER 的 λ_env。

## 3. RL 組別（B4-3）：7 組 × 3 個 seed

- 共同設定（沒有寫在表裡的部分）全部和對照組 A（IBRL soft）相同。
- 各方法自己的關鍵設定，照它的出處：A–E 照 B2，F、G 照 exp4 C5。

| 組 | arm | 誰執行 | TD target 在 s′ 用誰 | actor loss | 老師詢問 |
|---|---|---|---|---|---|
| **A IBRL soft**（對照） | `ibrl_soft` | Q soft：P(T) = σ(β ΔQ / Q_max)，β = 10 | Q soft | −Q | 每步 |
| **B TIGER＋IBRL soft** | `tiger_soft` | Q soft ＋ TIGER M1 目標觀測、M2 密集獎勵；無預訓練 | Q soft | −Q | 每步 |
| **C 隨機＋隨機** | `rand_rand` | 機率 0.5 老師 | 機率 0.5 老師 | −Q | 每步 |
| **D 隨機執行＋Q bootstrap** | `rand_qboot` | 機率 0.5 老師 | Q soft | −Q | 每步 |
| **E Q 執行＋隨機 bootstrap** | `q_randboot` | Q soft | 機率 0.5 老師 | −Q | 每步 |
| **F E1（ours）** | `e1` | exp4 `e1_k1`：每輪 episode 中，環境 i 在 (i + r) mod 5 = 0 時是純學生探測；其他環境每步以 p = 0.6 (1 − EMA) 讓老師執行；EMA 用探測的成功率更新，α = 0.02 | 只用學生（標準 TD3） | −Q | 只在老師執行時 |
| **G Live Q-filter BC** | `lqbc` | 永遠學生 | 只用學生 | λ1 (−Q) ＋ λ2 · BC，λ1 = λ2 = 1；BC 只用 Q(s, a_T) > Q(s, π(s)) 的標籤（線上 twin critic 取最小）；每次更新取 128 筆標籤 | 每步（存成標籤，FIFO 1M） |

說明：
- E1 的探測 episode 和 C5 一樣帶探索雜訊。這是已知會壓低 EMA 的問題，這次沒有修。

比較方式：

| 比較 | 回答什麼 |
|---|---|
| D vs C | 用 Q 選 TD target 有沒有用 |
| A vs D、E vs C | 用 Q 選誰執行有沒有用（A、C、D、E 是完整的 2 × 2） |
| F vs A、F vs G | E1 在弱老師下的表現 |
| B vs A | TIGER 在弱老師下的效果 |

## 4. 共同設定

和 B2 相同的部分：StackCube-v1、state（48 維）、`pd_ee_delta_pos`。

| 項目 | 設定 |
|---|---|
| reward | sparse：每一步處於成功狀態就是 1，否則 0；不提早結束，每個 episode 50 步 |
| replay 一開始放的 demo | **50 條**（和老師同一批） |
| RL 網路 | **actor 2 × 256、twin critic 2 × 256**（LayerNorm；actor dropout 0.5） |
| 學習器 | γ 0.99、n-step 3、lr 1e-4、batch 256、UTD 0.5、actor : critic = 1 : 1、探索雜訊 0.1（clip 0.3）、τ 0.01、learning starts 10K |
| 環境數 | 256 個訓練環境、64 個評估環境 |
| 長度和 seed | 每個 run 1M 步；seed 0、1、2；照 seed 排序（所有組的 seed 0 → seed 1 → seed 2） |
| TIGER | T_H = 10；controller mapping 沿用 B2 的（`runs/tmp2/EXP_B2/mapping.json`）；λ_env 用 Eq. 5 |
| checkpoint | 每 100K 步（在那之後的第一個 episode 結束時）存一次 `ckpt.pt`，內容包括網路、optimizer、replay、標籤、E1 狀態、計數器。只留最新一份，約 0.4 GB。要延長就用 `scripts/run_exp_b4.sh extend 2000000` 續跑 |
| W&B | online；project `MANISKILL_WANDB_PROJECT`（.env），group `EXP_B4`（smoke 是 `EXP_B4-smoke`），名稱 `<arm> s<seed>`；續跑時接同一個 run id |

## 5. 評估與判讀

- **評估**：每 25K 步跑 128 個 episode；跑完 1M 後再跑 512 個。
  - **學生單獨**（主要指標）：只用 actor，不加雜訊。TIGER 仍每 10 步從老師拿目標位姿。
  - **部署**（只有 A–E）：照該組的執行規則（Q soft 或隨機 0.5）。F、G 部署時只用學生，所以部署就等於學生單獨。
- **每個 run 的數字**：AUC（0–1M，學生）、SR@100K / 300K / 1M、第一次 ≥ 0.6 和 ≥ 0.9 的步數、最後 3 次評估的平均、老師執行步數和詢問次數。
- **診斷**：所有組都記錄以下數字，回答「Q 有沒有在做事」：
  - 每 10 步記一次 p(老師) 的 5% / 50% / 95% 分位數；
  - p 落在 0.4–0.6 的比例；
  - |ΔQ| / Q_max 的中位數；
  - 老師執行比例、bootstrap 選老師的比例；
  - E1 的 EMA 和 p；LQBC 的 BC loss 和過濾比例。
- **判讀標準**（開跑前定好）：兩組的學生 AUC 平均差 ≥ 0.05，而且 3 個 seed 中至少 2 個方向一致，才算「有差」。
  - **H1（Q bootstrap 有用）**：D > C。
  - **H2（Q 執行有用）**：A > D，而且 E > C。
  - **H3（TIGER 有用）**：B > A。
  - **H4（E1）**：F 和 A、G 比較，報告 AUC、到 0.9 的步數、老師用量。

## 6. 執行步驟

| 步驟 | 內容 | 狀態 |
|---|---|---|
| B4-0 | 程式：`experiments/exp_b4_teacher.py`、`exp_b4_run.py`、`test_exp_b4.py`、`scripts/run_exp_b4.sh` | ✅ 11 個 CPU 測試通過；CPU 端到端（CPU 模擬器，1 個環境）跑過 5 組和續跑 |
| B4-1 | 三個老師同時訓練 → 依序挑選 | 🔄 |
| B4-2 | smoke：7 組 × seed 0 × 50K 步；ibrl_soft 再從 50K 續跑到 75K（測試 checkpoint）；自動檢查 | ⏳ |
| B4-3 | 正式：21 個 run，一次最多 3 個（和其他實驗共用 GPU 1） | ⏳ |
| B4-4 | 結果：`results/EXP_B4/summary.md`、圖、`results/README.md` 新增一節 | ⏳ |

時間估計：
- 老師：flow 約 50 分鐘，MLP 幾分鐘，挑選每個 checkpoint 約 10 秒。
- smoke：約 20 分鐘。
- 正式：每個 run 約 1 小時，21 個 run 一次 3 個，約 7–8 小時。

## 7. 風險和注意事項

- **50 條 demo 的 flow 可能落不到 0.30–0.50。** 有 §2 的挑選規則；如果還是不行，鏈會停下來回報。
- **replay 只有 50 條 demo，1M 步可能不夠。** checkpoint 讓之後可以直接延長。
- **β = 10 作用在 Q / Q_max 上很平，A 可能接近隨機。** 新的 p 診斷紀錄會直接顯示這一點，之後可以加一組更尖銳的 β。
- **RL 寬度 256 和 TIGER 論文的 Table 4（1024）不同。** 所有組都用同一個寬度，所以比較仍然公平。
- **F、G 換到 B2 的學習器上。** C5 用的是 TD3、γ 0.9、UTD 0.125、256 寬、沒有 demo；這裡只保留它們各自的方法設定，所以數字不能和 C5 直接比。

## Update 2026-12-15 11:45: 50 demos too weak → 100 demos

- **50-demo attempt (chain 10:44–11:35, kept in `runs/tmp2/EXP_B4/teacher/`):** each teacher trained 100K steps. No checkpoint reached 0.30–0.50, so the chain stopped (rc=3).
  - flow: best 0.21 at 5K, then fell to 0.09 at 100K (overfitting).
  - mlp: best 0.12; last 0.10.
  - mlp_chunk: best 0.11; last 0.06.
- **User decision:** teachers (rows 34–36) and the RL replay both use 100 demos.
  - Demo file: `stackcube_rl_demos100.pt`, the first 100 of the 200 demos (4,899 steps). Slicing the first 50 the same way gives exactly the old 50-demo file.
  - Teachers go to `runs/tmp2/EXP_B4/teacher_d100/`, with a checkpoint every 2.5K steps (100K steps total) and the same 0.30–0.50 selection rule.
  - Teacher files are named `teachers/stackcube_*bc_demos100_pXX.pt`.
  - Everything else is unchanged.
