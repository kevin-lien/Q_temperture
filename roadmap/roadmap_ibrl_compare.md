# IBRL / RLPD / 我們的方法（EMA 老師排程）比較

這份 roadmap 有兩部分：

| 部分 | 任務 | 狀態 |
|---|---|---|
| **B（目前主線）** | FetchPush-v2：先重現 Exp 3 的 E1 曲線，再在同樣設定下和 IBRL 公平比較 | seeds 0–2 跑完（§B8）：E1 比 IBRL-hard 快很多；和 IBRL-soft 速度打平，但老師用得少；E1 的重現檢查 6/15 在範圍內 |
| C（計畫） | 更難的任務（FetchPickAndPlace、弱老師、同詢問預算）：見 [`roadmap_ibrl_compare_harder.md`](roadmap_ibrl_compare_harder.md) | 計畫 |
| A | ManiSkill3 StackCube-v1，200 條 demo、BC 老師 | seed 0 的 IBRL-H / IBRL-S / E1 跑完；RLPD seed 0 跑完後暫停 |

> **GPU 規則（見 `CLAUDE.md`）：只用 GPU 1（UUID `GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`）。GPU 0 是學長的，不碰；也不同時用兩張。**

---

# Part B：FetchPush — 重現 Exp 3 的 E1，再和 IBRL 公平比較（2026-12-12）

> **一句話目標**：用和 Exp 3 第一階段**完全相同**的設定（FetchPush、SPReD-E 54% 老師、無 demo、HER、γ 0.98）先重跑 E1，確認曲線和同學跑的一樣；再讓 IBRL 用**同一個老師、同一個學習器、同一組超參數**，只換「誰執行動作」和「TD target 用誰的動作」，比較兩者的學習速度和老師用量。

## B0. 為什麼換到 FetchPush

Part A（StackCube）裡 E1 輸給 IBRL，但那不是 E1 被驗證過的設定：

- E1 很強的結果（Exp 3）是 **FetchPush**、單一環境、HER、只有高斯 0.1 的探索。
- StackCube 沿用 Exp 2 StackCube 的探索：高斯 0.15 加上 **20% 完全隨機的動作**。探測 episode 也帶著這些隨機動作，所以探測成功率（約 0.5）遠低於 eval（約 0.85），p 一直降不下去，老師到最後仍執行約 25% 的步數。
- 所以先回到 E1 被驗證過的設定，確認能重現，再談和 IBRL 比。

## B1. IBRL 的兩種選擇規則（對照官方程式 `rl/q_agent.py`）

IBRL 在每一步有兩個候選動作：RL actor 的 $`a^{RL}`$、IL（BC）策略的 $`a^{IL}`$。用 **target critic**、多個 Q 取 min 來比較：

| 規則 | 官方名稱 | 選擇方式 |
|---|---|---|
| **hard** | `ibrl` | $`\arg\max_{a \in \{a^{RL}, a^{IL}\}} \bar Q(s,a)`$：Q 高的那個一定被選（0/1 的階梯函數） |
| **soft** | `ibrl_soft` | 依 $`\mathrm{softmax}(\beta \bar Q)`$ 抽樣，$`\beta = 10`$。只有兩個動作時 $`P(a^{IL}) = \sigma\big(\beta(\bar Q(s,a^{IL}) - \bar Q(s,a^{RL}))\big)`$：Q 比較低的那個仍有機率被選到 |

- 同一個規則用在兩個地方：**執行時**選誰的動作（actor proposal），以及 **TD target** 裡 $`s'`$ 用誰的動作（bootstrap proposal）。官方 `bootstrap_method` 預設等於 `act_method`。
- 官方設定：robomimic（Can、Square）用 soft；Meta-World 用 hard。
- 官方的 eval 是 RL ＋ BC 合起來的策略；這裡只評估學生（見 §B3）。

## B2. 實驗設定（和 Exp 3 第一階段相同；IBRL 原版的值列在旁邊對照）

| 項目 | 這次（所有組相同） | 為什麼 | IBRL 原版 |
|---|---|---|---|
| 任務 | FetchPush-v2，單一環境，episode 固定 50 步，sparse reward（成功 0、否則 −1） | 和 Exp 3 相同 | robomimic Can/Square、Meta-World |
| 老師 | `teachers/medium.npz`（SPReD-E 訓練 40 萬步，成功率 54%），IBRL 和 E1 用**同一個** | 和 Exp 3 第一階段相同 | 從 demo 訓練的 BC 策略 |
| demo | **不用**（`--no-fixed-demos`），三組都沒有 | 見下方「demo 的決定」 | Can 10 條、Square 50 條、Meta-World 3 條，預先放進 replay |
| HER | **開**（final 策略，每筆 1 個），三組都開 | FetchPush 的 sparse reward 沒有 HER 很難學；E1 的曲線是有 HER 跑出來的 | 沒有（任務不是 goal-conditioned） |
| 學習器 | TD3 / Q-filter agent（2 個 critic、256×2、無 LayerNorm），$`\lambda_2 = 0`$（不模仿）；設定檔 `configs/exp2/serial.yaml` | 和 Exp 3 相同 | 5 個 critic、1024 寬、actor dropout 0.5 |
| γ | **0.98** | E1 的曲線是 0.98 跑出來的；改成 0.9 就不是重現了。FetchPush 加 HER 的標準值 | 0.99（3-step return） |
| 學生探索 | 高斯 0.1，沒有隨機動作 | 和 Exp 3 相同 | 高斯 0.1 |
| 更新頻率 | 每個 episode（50 步）結束時 critic 更新 2 次（batch 1024）、actor 1 次；replay 超過 10,240 筆才開始 | 和 Exp 3 相同（見下方「UTD 的討論」） | 每 2 步 critic 更新 5 次（batch 256） |
| 長度 | 50 萬步 | 和 Exp 3 相同；Exp 3 的 E1 在約 18 萬步到 90% | 20–30 萬步 |
| Seed | **只跑 seed 0**（先看趨勢） | | |
| 評估 | 每 5,000 步跑 25 個 episode，**只有學生**、deterministic actor | 和 Exp 3 相同；E1 在評估時不能用老師，IBRL 也一樣，才公平 | RL ＋ BC 合起來評估 |

**demo 的決定：三組都不用 demo。**

- 要重現 E1 的曲線，E1 就不能有 demo（Exp 3 沒有）。如果只給 IBRL demo，就不公平。
- IBRL 原版的 demo 有兩個用途：訓練 BC 策略、預先放進 replay。這裡老師已經給定（SPReD-E），第一個用途不需要。只少了第二個（replay 預放），而 E1 也沒有。
- repo 裡現成的 FetchPush demo（`Demonstrations/Main/FetchPush-v2.pkl`）是 100 條、成功率只有 20%，不是 IBRL 那種專家 demo。
- 之後若想測「IBRL 加 demo 預放」，可以用老師跑出成功的 episode 當 demo，三組一起加，當成另一個實驗。

**UTD 的討論：維持每 50 步 2 次 critic 更新。**

- 以「梯度步數 ÷ 環境步數」算是 0.04，看起來很少。但每次用 batch 1024，加上 HER 讓 replay 筆數變兩倍，以「抽樣筆數 ÷ 環境步數」算約 41，並不少。這是 SPReD 論文 FetchPush 的設定（fix300），Exp 2、Exp 3 都用它。
- 改成每 20 步更新（或更多），學習速度會變，E1 的曲線就不能和 Exp 3 比。所以重現階段不改。
- 兩組用同一個更新頻率，比較是公平的。如果之後想知道 UTD 的影響，另外做一組「E1 和 IBRL 都提高 UTD」的實驗。

**soft 的溫度：$`T = 0.2`$（$`\beta = 5`$）。**

- IBRL 的 $`\beta = 10`$ 是在 robomimic 的 Q 尺度上（成功 reward 1，Q 約在 0 到 1）。FetchPush 的 Q 約在 −50 到 0，同樣的 $`\beta`$ 在這裡幾乎等於 hard。
- $`T = 0.2`$ 是 Exp 2 FetchPush 的 soft 和 Part A 的 IBRL-soft 用的值，維持一致。執行和 bootstrap 用同一個 $`T`$。

## B3. 組別（seed 0，50 萬步）

| 組 | 誰執行 | TD target 在 $`s'`$ 用的動作 | 老師詢問 |
|---|---|---|---|
| **E1**（重現） | 每 5 個 episode 有 1 個只讓學生做（探測）；其他 episode 每一步以機率 $`p = 0.6\,(1 - \bar s)`$ 讓老師做，$`\bar s`$ 是探測成功率的 EMA（$`\alpha = 0.02`$） | 學生（TD3 標準） | 只在老師執行時 |
| **IBRL-H** | $`\arg\max`$ 的 min-twin Q（hard） | $`\arg\max\{\bar Q(s', a^{RL}), \bar Q(s', a^{T})\}`$ | 每一步 ＋ 每次更新 1024 筆 |
| **IBRL-S** | 依 $`\sigma\big((\bar Q(s,a^T) - \bar Q(s,a^L))/T\big)`$ 抽樣 | 同樣的 soft 規則 | 每一步 ＋ 每次更新 1024 筆 |

E1 不用重寫：Exp 3 的程式（`repro/execution.py` 的 `ema` 模式、`experiments/exp3_adaptive.py` 的 `E1`）原封不動地跑。

之後視結果再加（不在這一批）：
- **Q-filter hard/soft 不加 bootstrap**（Exp 2 FetchPush 的 hard/soft）：分開「執行時用 Q 選」和「TD target 用老師」各自的效果。
- **R60**：Exp 3 最快的隨機比例。
- **seeds 1–4**。

## B4. IBRL 的實作（在 Exp 3 的程式上加，E1 的程式不動）

- **執行**：`repro/execution.py` 已經有 `hard`、`soft` 模式（Exp 2 FetchPush 的 Q-filter）：用學生的線上 critic、min-twin Q 比較老師和學生的動作。直接沿用。
  - 偏離：IBRL 原版在執行時用 target critic。$`\tau = 0.005`$ 下兩者差很小，為了少改程式先用線上 critic。
- **TD target（新加）**：`repro/agents/deterministic.py` 的 `target_values`：
  - $`a^{RL}`$ ＝ target actor 加 TD3 的 target noise（和現在一樣）。
  - $`a^{T}`$ ＝ 老師在**原始**（未正規化的）$`s'`$ 和這筆資料的目標 $`g`$ 上的動作。HER 改寫過目標的資料，就用改寫後的目標去問老師；老師本來就是 goal-conditioned，所以可以直接問。
  - hard：$`y = r + \gamma\,m \max(\bar Q'(s', a^{T}), \bar Q'(s', a^{RL}))`$；soft：以 $`\sigma((\bar Q'_T - \bar Q'_{RL})/T)`$ 抽樣選其中一個。$`\bar Q'`$ ＝ target critic 兩個 Q 取 min。
  - 老師在 CPU 上用 NumPy 算（`repro/teacher.py`，一次 1024 筆，每個 episode 2 次），不碰訓練的亂數。
  - 記錄：`exec/boot_teacher_fraction`（TD target 選老師的比例）、`exec/teacher_boot_queries`。
- **參數**：`repro/run_exp2.py` 加 `--bootstrap {none,hard,soft}`、`--boot-temperature`。不加時行為和現在完全相同，所以 E1 和既有的組不受影響。
- **啟動器**：`experiments/fetchpush_ibrl_compare.py`（以 `exp3_adaptive.py` 為底），組別 E1、IBRL-H、IBRL-S；**只接受 GPU 1**。
  - wrapper `scripts/run_fetchpush_ibrl_compare.sh` 預設 W&B offline（`scripts/run_exp3.sh` 寫死 online，不沿用），輸出在 `/tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare`。

## B5. 指標與判讀（事先寫下）

**重現檢查（E1 seed 0 vs Exp 3 的 E1）**：Exp 3 E1 的 5 個 seed：

| 指標 | Exp 3 seed 0 | Exp 3 5 seeds 平均 ± SD | 判定為「重現成功」 |
|---|---|---|---|
| 整條曲線平均成功率 | 0.767 | 0.739 ± 0.020 | 在平均 ± 2 SD 內（0.70–0.78） |
| 到 50% 的步數 | 140k | 146k ± 7k | 在 ± 2 SD 內（132k–160k） |
| 到 90% 的步數 | 175k | 183k ± 8k | 在 ± 2 SD 內（166k–200k） |
| 到 90% 時的老師步數 $`N^T_{90}`$ | 67.5k | 67.8k ± 1.2k | 在 ± 2 SD 內（65k–70k） |
| 老師總步數 | 71.3k | 71.8k ± 1.0k | 在 ± 2 SD 內（70k–74k） |

程式碼和 seed 都一樣，但 GPU 上的 PyTorch 運算不保證每次完全相同，所以用範圍而不是要求數字一模一樣。不在範圍內就先停下來查差異，不往下比。

**和 IBRL 比（seed 0）**：
- 主要：學習曲線（成功率 vs 步數）、到 50% / 90% 的步數。
- 老師用量：老師**執行**的步數 $`N^T`$、到 90% 時的 $`N^T_{90}`$，以及老師**詢問**次數（IBRL 每一步都問、TD target 也問；E1 只在執行時問）。
- 只有 1 個 seed，結論只當作趨勢；Exp 3 的 seed SD（到 90% 約 8k 步）可當參考：差距小於約 20k 步不算有差。

## B6. 步驟

| 步驟 | 內容 | 用 GPU？ | 狀態 |
|---|---|---|---|
| B-S0 | 設定討論、寫 roadmap（本節） | 否 | ✅ |
| B-S1 | 實作 §B4：`--bootstrap`（`deterministic.py`、`run_exp2.py`）、啟動器、wrapper | 否 | ✅ |
| B-S2 | CPU 測試：bootstrap 的 hard/soft 規則；不加 `--bootstrap` 時 TD target 和原本完全相同；老師在原始 $`s'`$ 和 HER 目標上的動作正確；啟動器拒絕 GPU 0 | 否（GPU 隱藏） | ✅ 9 passed |
| B-S3 | smoke：3 組 × seed 0 × 2 萬步，看 log 沒錯、速度、`exec/boot_teacher_fraction` 合理 | **GPU 1** | ✅（結果見下） |
| B-S4 | 正式：E1、IBRL-H、IBRL-S × seed 0 × 50 萬步，3 個同時跑 | **GPU 1** | ✅ 11:09–11:58 |
| B-S5 | 重現檢查（§B5 表）＋ 圖：成功率 vs 步數、成功率 vs 老師步數、老師執行比例、TD target 選老師的比例 | 否 | ✅ `assets/ibrl_compare/fetchpush/` |
| B-S6 | 看結果決定：seeds 1–4、不加 bootstrap 的 hard/soft、R60、提高 UTD | **GPU 1** | 待定 |

**smoke 結果（2026-12-12，seed 0，2 萬步，GPU 1，每個 worker 約 276 MB）**：

| 組 | 速度（步/秒） | 老師執行比例 | TD target 選老師 | 老師詢問：執行時 / TD target |
|---|---|---|---|---|
| E1 | 約 253 | 48%（＝ 0.6 × 80% 非探測 episode，學生還沒成功） | — | 9.5k / 0 |
| IBRL-H | 約 183 | 14% | 7% | 20k（每一步）/ 610k |
| IBRL-S | 約 185 | 39% | 42% | 20k / 610k |

2 萬步時三組的成功率都是 0.12–0.16，是 FetchPush 一開始就已經在目標上的比例，學習還沒開始。

實作時多改的一處：`repro/logging.py` 原本只允許 W&B online。加了明確的開關，`SPRED_WANDB_OFFLINE=1` 且 `WANDB_MODE=offline` 時才用 offline；wrapper 預設設這個開關。其他實驗的行為不變。

**時間估計**：Exp 3 每個 worker 約 187 步/秒，50 萬步約 45 分鐘。IBRL 每一步要問老師、每次更新要算 1024 筆老師動作，可能慢一些。3 個同時跑約 1 小時。FetchPush 是 CPU 模擬，學習器在 GPU 1，記憶體用量小。

**指令**（B-S1 完成後才能用）：

```bash
cd ~/Q_temperture && git switch ibrl_compare
scripts/run_fetchpush_ibrl_compare.sh test                                   # B-S2（CPU）
scripts/run_fetchpush_ibrl_compare.sh --validate-only                        # 列出 3 個 run 的參數
scripts/run_fetchpush_ibrl_compare.sh --max-steps 20000 --run-root /tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare/smoke   # B-S3
nohup scripts/run_fetchpush_ibrl_compare.sh > /tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare.log 2>&1 &              # B-S4
scripts/run_fetchpush_ibrl_compare.sh results                                # B-S5
```

## B8. 結果（seeds 0–2，2026-12-12）

![FetchPush](../assets/ibrl_compare/fetchpush/fig_compare.png)

數字全部在 `assets/ibrl_compare/fetchpush/summary.md`。

**重現檢查**（事先定的標準：每個值都在 Exp 3 E1 五個 seed 的平均 ± 2 SD 內）：15 個值有 6 個在範圍內，**依標準算未通過**。

| 指標 | 這次 s0 / s1 / s2 | 這次平均 ± SD | Exp 3 平均 ± SD |
|---|---|---|---|
| 整條曲線平均成功率 | 0.752 / 0.733 / 0.702 | 0.729 ± 0.026 | 0.739 ± 0.020 |
| 到 50% 的步數 | 145k / 145k / 160k | 150k ± 9k | 146k ± 6.5k |
| 到 90% 的步數 | 200k / 190k / 230k | 207k ± 21k | 183k ± 8.4k |
| 到 90% 時的老師步數 | 70.9k / 64.4k / 74.4k | 69.9k ± 5.1k | 67.8k ± 1.2k |
| 老師總步數 | 74.1k / 68.0k / 76.5k | 72.9k ± 4.4k | 71.8k ± 1.0k |

- 平均值都接近（曲線平均、到 50%、老師步數差 1–3%），但 seed 之間的差異比 Exp 3 大，到 90% 平均晚約 24k 步（主要是 seed 2 的 230k）。Exp 3 的 SD 很小（老師步數 SD 只有 1.2k），±2 SD 這個標準很嚴。
- 讀法：E1 的行為重現了（同樣的曲線形狀、p 在約 200k 降到 0、老師總用量約 72k），但到 90% 的速度沒有完全重現。比較 E1 和 IBRL 時用的是同一批 E1 run，所以不影響下面的比較。

**E1 vs IBRL（3 seeds，平均 ± SD）**：

| 組 | 曲線平均 | 最後 5 次 | 到 50% | 到 90% | 到 90% 時的老師步數 | 老師總步數 | 老師執行比例 | 問老師：執行時 / TD target |
|---|---|---|---|---|---|---|---|---|
| **E1** | **0.729 ± 0.026** | 0.987 | **150k ± 9k** | **207k ± 21k** | **69.9k ± 5.1k** | **72.9k ± 4.4k** | 14.6% | 73k / 0 |
| IBRL-soft | 0.706 ± 0.025 | 1.000 | 165k ± 13k | 208k ± 26k | 81.8k ± 9.3k | 187.1k ± 1.9k | 37.4% | 500k / 20.3M |
| IBRL-hard | 0.504 ± 0.061 | 0.979 | 265k ± 18k | 373k ± 29k | 102.1k ± 6.5k | 138.7k ± 4.0k | 27.7% | 500k / 20.3M |

依 seed 配對（E1 − IBRL）：

| 比較 | 到 90% 的步數差（s0, s1, s2） | E1 較快 | 到 90% 時老師步數差 | E1 用較少老師 |
|---|---|---|---|---|
| E1 − IBRL-hard | −140k, −200k, −160k | 3/3 | −24.5k, −38.2k, −33.9k | 3/3 |
| E1 − IBRL-soft | −30k, +10k, +15k | 1/3 | −19.0k, −7.2k, −9.5k | 3/3 |

- **對 IBRL-hard**：E1 每個 seed 都快很多（到 90% 早 140–200k 步），老師也用得少。
- **對 IBRL-soft**：**速度打平**（到 90% 207k vs 208k，1/3 個 seed E1 較快）；但 E1 到 90% 時的老師步數少約 15%（3/3），老師總用量只有 IBRL-soft 的 39%。原因在中間兩張圖：E1 學生學會後 p 降到 0；IBRL 在學生已經 100% 成功後，仍有約 35–40% 的步讓老師執行、TD target 也有約 40% 用老師。
- seed 0 看到的「比 IBRL-soft 早 30k 步」沒有在 seeds 1–2 出現，所以不能說 E1 比 IBRL-soft 快。
- 這是在 E1 原本的設定下的比較（Exp 3：沒有 demo、每個 episode 只更新 2 次、只評估學生、老師詢問不限）。和官方 IBRL 的差別，以及要補的檢查（IBRL 評估「RL＋老師」、三組都給 demo、三組都提高更新頻率），見 `roadmap_ibrl_compare_harder.md`。

## B9. 公平性檢查 D1：三組都評估「學生＋老師」（3 seeds，2026-12-12）

![D1](../assets/ibrl_compare/fetchpush_assisted/fig_assisted.png)

- 做法：每 5k 步除了原本「只評估學生」的 25 個 episode，再用**同樣的 25 個起始狀態**評估「學生＋老師」：每一步由該組自己的 online critic（兩個 Q 取小）比較學生和老師的動作，選 Q 大的。三組（E1、IBRL-hard、IBRL-soft）用同一條規則。只改評估，不改訓練：評估時問老師不計入詢問次數、隨機數和 normalizer 都隔離。
- 驗證：這批 run 的訓練記錄（critic loss、只評估學生的成功率、老師步數）和 Part B 的 run 每一列都完全相同，所以訓練是可重現的，加評估沒有影響訓練。
- 數字：`assets/ibrl_compare/fetchpush_assisted/summary.md`。

| 組 | 只評估學生：曲線平均 | 學生＋老師：曲線平均 | 學生＋老師：到 90%（s0, s1, s2） | 學生＋老師：到 90% 平均 | 最後 5 次評估中老師的比例 |
|---|---|---|---|---|---|
| **E1** | 0.729 | **0.747 ± 0.024** | 180k, 195k, 230k | **202k ± 26k** | 26% |
| IBRL-soft | 0.706 | 0.728 ± 0.014 | 235k, 210k, 195k | 213k ± 20k | 25% |
| IBRL-hard | 0.504 | 0.551 ± 0.065 | 305k, 365k, 390k | 353k ± 44k | 26% |

依 seed 配對（學生＋老師，到 90% 的步數，E1 − IBRL）：對 IBRL-hard −125k、−170k、−160k（3/3 E1 較快）；對 IBRL-soft −55k、−15k、+35k（2/3 E1 較快）。

讀法：
- 加上老師評估，**IBRL-hard 受益最多**（曲線中段早 20–40k 步），但仍比 E1 慢約 150k 步。
- E1 也會受益（它的 critic 一樣可以選老師）。在三組都用「學生＋老師」評估時，E1 和 IBRL-soft 還是打平（202k vs 213k，差距在一個 SD 內）。
- 所以「只評估學生」不是 E1 看起來好的原因；B8 的結論不變：E1 和 IBRL-soft 一樣快、比 IBRL-hard 快很多，而且用的老師少很多。
- 學生已經接近 100% 成功時，三組的評估中仍有約 26% 的步選老師，應該是兩個動作 Q 差不多的步（例如物體已經在目標上）。

## B7. 限制（事先寫下）

- 只有 seed 0，結論只是趨勢。
- 沒有 demo：IBRL 少了「demo 預放進 replay」這一項。這是為了和 E1（Exp 3）的設定一致，報告時要寫清楚。
- 學習器是 Exp 3 的 TD3（2 critic、256×2），不是 IBRL 的 5 critic、1024 寬、dropout。比較的是「怎麼用老師」，不是網路。
- 只評估學生；IBRL 原版評估的是 RL ＋ BC 合起來的策略，數字會比只評估學生高。
- soft 的溫度沒有調；$`T = 0.2`$ 是沿用。

---

# Part A：ManiSkill3 StackCube-v1（200 條 demo、BC 老師）

> 2026-12-12 10:40：seed 0 的 IBRL-H（0.98）、IBRL-S（0.95）、E1（0.87）跑完；使用者要求停掉 seed 1，RLPD seed 0 跑完後這部分暫停，改做 Part B。

> 設計改動見 §4.1、§4.2；進度與指令見 §12。
>
> **GPU 規則（見 `CLAUDE.md`）：只用 GPU 1（UUID `GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`）。GPU 0 是學長的，不碰；也不同時用兩張。Claude 不自己啟動 GPU 工作，只給指令（使用者 2026-12-12 明確允許 Claude 在 GPU 1 上跑這個比較的 smoke 和 3 seeds）。** 啟動器和 `scripts/run_maniskill_compare.sh` 遇到 GPU 0 直接報錯。
>
> 環境、超參數、老師、seed **全部照 StackCube Exp 2**（分支 `origin/exp2-execution-nodemo`，commit `128d99b`，`experiments/maniskill_*.py`）。新的組只改「誰執行動作」和「TD target 用誰的動作」，其他一行都不動。

> **一句話目標**：在 StackCube（同一份 200 條官方 demo、從它訓練的 45.9% BC 老師）上，比較 IBRL、RLPD 和 Exp 3 的 EMA 老師排程（E1），看 E1 能不能**用比 IBRL 少很多的老師步數，學得一樣好或更好**，並且比 RLPD 好。

---

## 0. 已知的結果：StackCube Exp 2（3 seeds，5M 步）

數字是從 Exp 2 的圖上讀的（trailing-5 平均，5M 時）：

| 組 | 5M 成功率 | 老師執行比例 | 備註 |
|---|---|---|---|
| Live Q-filter BC | ≈ 0.97 | 0（老師不執行，每一步都被詢問） | 約 1.2M 步就到 0.94，**最好** |
| Random 50% | ≈ 0.92 | 0.50 | 執行類的組裡最好 |
| Random 30% | ≈ 0.85 | 0.30 | 前 0.8M 幾乎沒有進展 |
| Random 70% | ≈ 0.80 | 0.70 | 比 50% 差：老師太多反而拖住 |
| Q-filter soft（T = 0.2） | ≈ 0.79 | 0.47 → 0.34 | 早期快，1.4M 後停在 0.7–0.8 |
| Q-filter hard | ≈ 0.70 | ≈ 0.30 | 最差 |
| 老師 | 0.473 | — | 512 episodes |

觀察：

- 這裡的 Q-filter **只用在執行**，TD target 還是學生自己的動作。IBRL 多了一件事：**TD target 也在老師、學生的動作之間選**（bootstrap proposal）。所以「Exp 2 的 Q-filter」和「IBRL」差的正是這一項，這個實驗可以直接量它的效果。
- Exp 2 沒有 RLPD（無 demo，RLPD 沒有離線資料可用），也沒有隨學生進步而下降的老師比例。
- Random 70% < Random 50%，代表老師比例太高、太久會拖住學生。這正是 EMA 排程要解決的問題（學生學會就撤掉老師）。

---

## 1. 共同設定（全部照 Exp 2，不改）

| 項目 | 設定（來源：`maniskill_exp2.py`、`maniskill_exp2_run.py`、`maniskill_core.py`） |
|---|---|
| 任務 | ManiSkill3 `StackCube-v1`，`obs_mode=state`，`control_mode=pd_ee_delta_pos`，GPU 模擬（`sim_backend=gpu`） |
| Reward | **sparse**（Exp 2 圖的標題）。程式預設是 `normalized_dense`，**要和學弟妹確認 Exp 2 實際用的參數**（§10） |
| 平行環境 | 訓練 256 個，評估 64 個；`ignore_terminations=True`，每個 episode 固定 50 步，256 個環境同時重置 |
| Demo / 資料集 | **無**（Exp 2 是 no-demo）。唯一的外部知識是老師策略 |
| 老師 | Exp 2 的凍結 TD3 actor（`maniskill_teacher.py` 訓練，選 512 episodes 成功率 **0.473** 的 checkpoint），確定性，不加雜訊 |
| 學生 | TD3：actor / twin critic 各 256×2，critic LayerNorm；lr 3e-4；$`\gamma = 0.9`$；$`\tau = 0.005`$；target noise 0.2（clip 0.5）；policy delay 2 |
| 探索 | Gaussian 0.15 ＋ 20% 均勻隨機動作（`random_eps`） |
| 更新 | UTD 0.125：每 256 個 env step 做 32 次 critic 更新（16 次 actor）；batch 256；CUDAGraph |
| Replay | 1M，GPU 上，FIFO；只存實際執行的動作；`learning_starts` 10k |
| 長度 | 5M env steps |
| Seeds | 0、1、2（和 Exp 2 相同） |
| 評估 | 每 50k 步，128 episodes，**只評學生**、確定性；主要指標 `success_at_end`，另記 `success_once` |

---

## 2. 組別

### 2.1 直接沿用 Exp 2（同一份程式、同樣 seeds，不重跑）

R30、R50、R70、soft、hard、Live Q-filter BC。需要 Exp 2 每個 run 的 `metrics.jsonl`、`run.json`（§10）。

### 2.2 新跑的組（3 seeds × 5M）

| 代號 | 組 | 執行時怎麼選 $`z_t`$ | TD target 的下一個動作 $`a'`$ | 用途 |
|---|---|---|---|---|
| **R50a** | Random 50%（錨點） | $`\mathrm{Bernoulli}(0.5)`$ | 學生 | **確認這台機器重跑和 Exp 2 一致**，沿用的組才能放在一起比 |
| **IBRL-H** | IBRL（hard，論文主版本） | $`\arg\max_{a\in\{a^L,a^T\}} Q(s,a)`$ | $`\arg\max_{a\in\{\tilde a^L,a^T\}} \bar Q(s',a)`$ | IBRL |
| **IBRL-S** | IBRL（soft，$`T = 0.2`$） | $`\sigma\big((Q(s,a^T)-Q(s,a^L))/T\big)`$ 的機率選老師 | 同左規則，用 $`\bar Q`$ | IBRL |
| **RLPD** | RLPD，離線資料 ＝ 同一份 200 條 demo（§4.1） | 沒有老師執行 | 學生 | RLPD |
| ~~RLPD-1M / RLPD-M~~ | 取消（改用 demo，§4.1） | | | |
| **E1** | **我們的方法**：EMA 線性 $`p_0 = 0.6`$ | $`\mathrm{Bernoulli}(p_e)`$，§3 | 學生 | 主要版，和 Exp 3 完全相同 |
| **E1-B** | EMA ＋ 老師 bootstrap | $`\mathrm{Bernoulli}(p_e)`$ | $`\mathrm{Bernoulli}(p_e)`$ 選老師或學生 | 探索性：IBRL 的 bootstrap 這一招對我們的方法有沒有幫助 |

$`Q = \min(Q_1, Q_2)`$（線上 critic，和 Exp 2 的 hard / soft 一樣）；$`\bar Q`$ 是 target critic 的 min；$`\tilde a^L = \pi_{\bar\phi}(s') + \text{clip}(\epsilon)`$ 是 TD3 原本的 target 動作；$`a^T = \pi_T(s')`$。

21 個 run（RLPD-M 要等 E1 跑完才知道資料量）。

**各組之間只差一件事：**

```
hard ──(+ bootstrap 選擇)──> IBRL-H          soft ──(+ bootstrap 選擇)──> IBRL-S
R50  ──(固定 0.5 → EMA 遞減)──> E1 ──(+ bootstrap Bernoulli(p))──> E1-B
RLPD-M：同樣的老師步數，一次在開頭收成離線資料，而不是邊學邊讓老師執行
```

**IBRL 的比較對象事先定為「IBRL-H、IBRL-S 中曲線平均較高的那個」**，讓 IBRL 用它最好的版本，對我們比較嚴格。

### 2.3 看完 §2.2 再決定的組

| 代號 | 組 | 什麼情況要跑 |
|---|---|---|
| E2 | EMA 對照老師，$`s_T = 0.473`$ | E1 成功時（Exp 3 中最省老師） |
| E3 | EMA 平方 | 同上 |
| 加 seeds 3、4 | 主要的組（E1、較好的 IBRL、R50a） | Q1 的差距落在 3 個 seed 分不出來的範圍時 |
| RLPD-UTD1 | RLPD，UTD 提高 8 倍 | RLPD 明顯落後、需要確認不是 UTD 太低時（§4.3） |

---

## 3. 我們的方法在平行環境上的定義

Exp 3 是單一環境，一次一個 episode。這裡 256 個環境同步，**每 50 步就有 256 個 episode 同時結束**，稱為一「輪」$`r`$（＝ 12,800 env steps）。

### 3.1 探測 episode

```math
\text{第 } r \text{ 輪的環境 } i \text{ 是探測 episode} \iff (i + r) \bmod M = 0,\qquad M = 5
```

每輪約 51 個環境整個 episode 由學生執行（含探索雜訊，和平常一樣進 replay）；用 $`(i + r)`$ 輪流，避免固定某幾個環境當探測。

### 3.2 成功率 EMA

一輪結束時，有 $`K`$ 個探測 episode，成功率平均 $`\bar x_r`$（用 `success_at_end`，和評估指標相同）。等同對每個探測 episode 用 $`\alpha = 0.02`$ 更新一次（順序取平均）：

```math
\bar s_r=(1-\alpha)^{K}\,\bar s_{r-1}+\big(1-(1-\alpha)^{K}\big)\,\bar x_r,\qquad \bar s_{-1}=0
```

**時間常數**：$`1/\alpha = 50`$ 個探測 episode ≈ 1 輪 ≈ 12.8k 步。Exp 3（FetchPush）是 250 個 episode ≈ 12.5k 步，**兩者幾乎相同**，所以參數不用改。

### 3.3 老師比例

非探測環境在第 $`r`$ 輪的每一步各自抽：

```math
p_r=p_0\cdot f(\bar s_{r-1}),\qquad z_{t,i}\sim\mathrm{Bernoulli}(p_r)
```

| 組 | $`f(\bar s)`$ | $`p_0`$ | $`M`$ | $`\alpha`$ |
|---|---|---|---|---|
| E1、E1-B | $`1-\bar s`$ | 0.6 | 5 | 0.02 |
| E2 | $`\mathrm{clip}((s_T-\bar s)/s_T,0,1)`$，$`s_T = 0.473`$ | 0.6 | 5 | 0.02 |
| E3 | $`(1-\bar s)^2`$ | 0.6 | 5 | 0.02 |

**參數全部沿用 Exp 3，不針對 StackCube 調。** 開頭的實際老師比例是 $`0.6 \times 4/5 = 0.48`$，和 R50、IBRL-S 起點相近。

注意：Exp 2 的圖中 R50 最好、R70 變差。$`p_0 = 0.6`$ 是在 FetchPush 上挑的，這裡等於直接檢查「不調參數」的說法。

### 3.4 E1-B 的 bootstrap

TD target 的每一筆各自抽 $`\mathrm{Bernoulli}(p_r)`$，抽到 1 用 $`a^T = \pi_T(s')`$，否則用 $`\tilde a^L`$。$`p_r`$ 是更新當下的值。$`p \to 0`$ 之後 E1-B 和 E1 相同。

---

## 4. IBRL、RLPD 在這個設定下怎麼做

### 4.1 老師與資料（2026-12-12 改成 IBRL 的作法）

原本打算用 Exp 2 的 RL 老師（47.3%）並讓老師跑 rollout 當 RLPD 的離線資料。拿不到那個 checkpoint，自己用 TD3 從頭訓練 2M 步成功率約 0，所以改成 IBRL repo 的作法：**demo → BC 老師**，三個方法用同一份 demo、IBRL 和 E1 用同一個老師。

| | 內容 |
|---|---|
| demo | ManiSkill 官方 StackCube-v1 demo 的 `rl` 組（PPO 產生、902 條都成功、`pd_ee_delta_pos`、≤ 50 步）。取前 **200 條**（9,897 步），在我們的環境用 `set_state_dict` 逐步重建 48 維 obs；reward ＝ 下一個狀態是否成功（sparse），mask ＝ 1。重播檢查：從記錄的狀態執行動作，obs 誤差平均 0.0029。`experiments/maniskill_demos.py` |
| BC 老師 | IBRL 的 BC 配方：MLP 3×1024、dropout 0.5、tanh 輸出、Adam 1e-4、batch 256、梯度裁切 100、200k 步，每 10k 步用 128 個 episode 評估取最好的（150k 步）。最後用 512 個 episode（seed 90000）評估：**success_at_end 45.9%**（success_once 54.9%），和 Exp 2 老師的 47.3% 相近。`experiments/maniskill_bc.py` |
| 為什麼 200 條 | IBRL 在 Square 用 50 條；這裡 50 條的 BC 只有 4.1%，太弱，200 條才到 Exp 2 老師的水準 |
| IBRL、E1 | 同一個 BC 老師（`teachers/bc_demos200.pt`）；**demo 預先放進 replay**（IBRL 原版也這樣做），之後照常加入線上資料 |
| RLPD | 同一份 demo 當離線資料（每個 batch 128 線上 ＋ 128 離線），沒有老師 |

所以 $`N^T_{\text{offline}} = 0`$（§5 的 RLPD 欄不再有老師 rollout）；RLPD-M 不需要了。

### 4.2 （已取消）老師 rollout 當 RLPD 的離線資料

`experiments/maniskill_teacher_rollout.py` 還在，但正式比較不用。

### 4.3 RLPD 的網路與更新

照 repo 裡官方 RLPD 的 PyTorch 參考實作 `repro/agents/reference_torch/rlpd.py`：SAC、10 個 critic（隨機取 2 個的 min）、LayerNorm、自動溫度、3×256、每個 batch 128 線上 ＋ 128 離線。

**一個必要的偏離**：RLPD 原本 UTD = 20。這裡 5M 步 × 20 ＝ 1 億次更新，跑不動。主要版用和其他組相同的 UTD 0.125（每 256 步 32 次 critic 更新），所以比較的是「同樣運算量下」的 RLPD。RLPD-UTD1（§2.3）視結果再跑。$`\gamma = 0.9`$ 和其他組相同。

### 4.4 IBRL 的偏離

- 骨架用 Exp 2 的 TD3（2 critics、256×2），**不是** IBRL 的 RED-Q（5 heads）、actor dropout 0.5。這樣比較的是「選擇規則」，網路相同。
- 執行時用線上 critic（和 Exp 2 hard / soft 一樣），IBRL 原版用 target critic；TD target 的選擇用 target critic（和原版一樣）。
- soft 的溫度沿用 Exp 2 的 $`T = 0.2`$（IBRL 原版 $`\beta = 10`$，即 $`T = 0.1`$，但那是 Square 的 Q 尺度；StackCube $`\gamma = 0.9`$、sparse reward 下 Q 最大約 10）。這樣 IBRL-S 和 Exp 2 soft 只差 bootstrap 一項。

---

## 5. 老師用量

| 量 | 定義 | R50 | IBRL-H/S | RLPD | E1 | E1-B | Live BC |
|---|---|---|---|---|---|---|---|
| $`N^T_{\text{exec}}`$ | 老師在訓練中實際執行的步數 | 0.5 × 5M | 依 Q | 0 | 依 $`p_r`$ | 依 $`p_r`$ | 0 |
| $`N^T_{\text{offline}}`$ | 為離線資料跑的老師步數 | 0 | 0 | 0（用 demo） | 0 | 0 | 0 |
| $`N^T_{\text{query}}`$ | 在環境狀態上詢問老師的次數 | 每一步 * | 每一步 | 0 | 只在 $`z=1`$ 時 | 只在 $`z=1`$ 時 | 每一步 |
| $`N^T_{\text{boot}}`$ | TD target 中詢問老師的次數 | 0 | 每次更新 256 | 0 | 0 | 到 $`p=0`$ 為止 | 0 |

\* Exp 2 的程式在 random 模式下也每一步都問老師（為了記錄 Q 差），邏輯上只需要在 $`z=1`$ 時問；報告兩種都列。

**主要的預算**：$`N^T = N^T_{\text{exec}} + N^T_{\text{offline}}`$（老師實際「做」的步數，和 Exp 3 一致）。$`N^T_{90}`$：成功率到 0.9 時已用掉的 $`N^T`$。

---

## 6. 指標

令 $`y_i`$ 為第 $`i`$ 次評估的 `success_at_end`（每 50k 步，共 100 次），$`\tilde y_i`$ 為最近 5 次平均（和 Exp 2 圖相同）。

| 指標 | 定義 |
|---|---|
| **整條曲線平均（主要）** | $`\frac{1}{100}\sum_i y_i`$ |
| 到 0.5 / 0.8 / 0.9 的步數 | 第一個 $`\tilde y_i \ge x`$ 的步數；沒到記 5M，並標出幾個 seed 有到 |
| 最終成功率 | 最後 5 次評估平均 |
| $`N^T`$、$`N^T_{90}`$、$`N^T_{\text{query}}`$ | §5 |
| `success_once` | 次要 |

圖：(1) 成功率對訓練步數，(2) 成功率對 $`N^T`$，(3) 老師執行比例對訓練步數（E1 加畫 $`p_r`$ 和 $`\bar s_r`$）。

---

## 7. 要回答的問題與判讀方式（事先指定）

**統計力**：只有 3 個 seed（和 Exp 2 相同）。報 mean ± sample SD、每個 seed 的值，以及同 seed 差的平均。3 個 seed 的 $`t`$ 分布 95% 信賴區間係數是 4.30，非常寬，所以**這一輪的結論都只算趨勢**；Q1 若接近門檻，補 seeds 3、4（§2.3）。

| # | 問題 | 比較 | 判讀 |
|---|---|---|---|
| **Q1（主要）** | 用少很多的老師，能不能和 IBRL 一樣好？ | E1 vs IBRL（H、S 較好的那個） | **成立**：曲線平均差 ≥ −0.03 且 3/3 seed 的 $`N^T`$ ≤ IBRL 的 50%。曲線平均差 > 0 且 3/3 seed 較好，稱「比 IBRL 好」 |
| **Q2（主要）** | 比 RLPD 好嗎？ | E1 vs RLPD（同一份 demo） | 曲線平均差 > 0 且 3/3 seed 較好 |
| Q3 | IBRL 的 bootstrap 選擇有沒有用？ | IBRL-H − hard、IBRL-S − soft | 探索性 |
| Q4 | 撤掉老師有沒有用？ | E1 − R50a | 探索性 |
| Q5 | 我們的方法加上老師 bootstrap？ | E1-B − E1 | 探索性 |
| Q6 | 和最好的 Exp 2 方法比 | E1、IBRL vs Live Q-filter BC | 參考；Live BC 每一步都問老師，預算的意義不同 |
| Q0（前提） | 這台機器的結果和 Exp 2 一致嗎？ | R50a vs Exp 2 的 R50 | 曲線平均差在兩組 seed SD 以內，才把沿用的組放進同一張圖；否則 Exp 2 的組要在這台重跑 |

只有 Q1、Q2 是主要問題，門檻在看到結果前定好，不再改。

---

## 8. 實作（在 Q_temperture）

> §8、§9 是最初的計畫（RL 老師、RLPD-1M/RLPD-M）；實際做法以 §4.1 和 §12 為準。

### 8.1 程式放哪裡

從 `exp3_adaptive` 開新分支 `ibrl_compare`，把 Exp 2 的 ManiSkill 檔案拿過來：

```bash
git switch -c ibrl_compare
git checkout origin/exp2-execution-nodemo -- experiments/maniskill_core.py experiments/maniskill_exp2.py \
    experiments/maniskill_exp2_run.py experiments/maniskill_exp2_results.py experiments/maniskill_teacher.py \
    experiments/test_maniskill_exp2.py scripts/run_maniskill_exp2.sh
```

原檔案裡寫死的 `/home/ronaldou/...`、`/tmp2/ronaldou/...` 改成讀 `.env`（`MANISKILL_PYTHON`、`MANISKILL_OUTPUT_ROOT`、`WANDB_DIR`）。

### 8.2 要改、要加的檔案

| 檔案 | 內容 |
|---|---|
| `experiments/maniskill_core.py` | `ActionSelector` 加 `ema` 模式（§3：探測遮罩、每輪的 $`p_r`$、只在 $`z=1`$ 時問老師）、`ibrl_hard` / `ibrl_soft`（執行規則同 hard / soft）。新增 `end_round(success_at_end)` 更新 $`\bar s`$。`TD3Agent` 加 `bootstrap_rule`（`none` / `hard` / `soft` / `bernoulli`），在 eager 和 CUDAGraph 兩條路徑的 TD target 裡加老師候選動作；$`p`$ 放在 GPU tensor 裡原地更新，不用重新 capture graph |
| `experiments/maniskill_rlpd.py` | 把 `repro/agents/reference_torch/rlpd.py` 搬到 GPU 批次版本 ＋ `OfflineBuffer`，128 ＋ 128 對稱抽樣 |
| `experiments/maniskill_teacher_rollout.py` | 產生 RLPD 的離線資料（老師確定性 rollout，存成 `.pt`，記錄步數與成功率） |
| `experiments/maniskill_exp2_run.py` | 接上新模式；每輪結束呼叫 `selector.end_round`；新增記錄欄位 |
| `experiments/maniskill_compare.py` | 啟動器（以 `maniskill_exp2.py` 為底）：§2 的組、批次；**只接受 GPU 1 的 UUID**；RLPD-M 的資料量自動從 E1 結果算出並記在 `campaign.json` |
| `experiments/maniskill_compare_results.py` | 合併沿用的 Exp 2 run 和新 run；§6 指標、§7 表格、三張圖 |
| `experiments/test_maniskill_exp2.py` | §8.3 的測試 |

新的記錄欄位：`exec/teacher_steps_total`、`exec/teacher_queries`、`exec/teacher_boot_queries`、`exec/p`、`exec/student_success_ema`、`exec/probe_episodes`、`exec/boot_teacher_fraction`。

### 8.3 測試（CPU 可跑的部分先跑，GPU 部分在 smoke 時跑）

1. 探測環境整輪 $`z = 0`$、每輪約 $`256/M`$ 個、輪流；只有探測 episode 改變 $`\bar s`$；§3.2 的公式和逐筆更新的平均一致。
2. $`p_r = p_0 f(\bar s)`$ 三種形式的數值；`ema` 模式的老師詢問次數 ＝ $`N^T_{\text{exec}}`$。
3. IBRL bootstrap：老師動作的 $`\bar Q`$ 較高時 hard 一定選老師；soft 的比例符合 sigmoid；`bootstrap_rule=none` 時和 Exp 2 的 TD target 完全相同。
4. **CUDAGraph 和 eager 路徑在同一組 batch 上算出的 target 相同**（含老師候選）；改 $`p`$ 後 graph 不重 capture。
5. RLPD：每個 batch 恰好 128 線上 ＋ 128 離線；10 critic 取 2 的 min。
6. 錨點：`ema` 模式固定 $`p = 0.5`$、不設探測時，抽樣分布和 `random` 0.5 相同。

### 8.4 執行步驟（每一步開跑前先問過使用者）

```bash
python -m pytest experiments/test_maniskill_exp2.py                                   # 1. 測試
scripts/run_maniskill_compare.sh --arms R50a,IBRL-H,E1,RLPD-1M --seeds 0 \
    --max-steps 200000 --run-root $MANISKILL_OUTPUT_ROOT/compare-smoke                 # 2. smoke：量 SPS、GPU 記憶體
scripts/run_maniskill_compare.sh --rollout-teacher --steps 1000000                    # 3. RLPD 離線資料
scripts/run_maniskill_compare.sh --batch 1 --validate-only                            # 4. 列出參數
scripts/run_maniskill_compare.sh --batch 1                                            # 5. 第一批
scripts/run_maniskill_compare.sh --batch 2                                            # 6. RLPD-M（需要 E1 結果）
python experiments/maniskill_compare_results.py --exp2-root <Exp 2 結果> \
    --root $MANISKILL_OUTPUT_ROOT/compare --out assets/ibrl_compare                    # 7. 報告
```

---

## 9. 排程與運算量（只用 GPU 1）

| 批次 | 組 | run 數 | 步數 |
|---|---|---|---|
| 0 | smoke（4 組 × 200k）、老師 rollout 1M | — | 約 1.8M |
| 1 | R50a、IBRL-H、IBRL-S、RLPD-1M、E1、E1-B | 18 | 90M |
| 2 | RLPD-M | 3 | 15M |
| 2b（視結果） | E2、E3、seeds 3–4、RLPD-UTD1 | 6–15 | 30–75M |

- **時間還不能估**：要看 smoke 量到的 SPS。Exp 2 的 `run.json` 裡有 `elapsed_seconds`，拿到後可以先估。啟動器上限同時 4 個（Exp 2 預設 2 個），GPU 1 只有 12 GB。
- ManiSkill 的 GPU 模擬吃 GPU、不太吃 CPU；Exp 3 第二階段（FetchPush）吃 CPU、不太吃 GPU。**兩個可以同時在 GPU 1 上跑**，但要在 smoke 時確認 GPU 1 的記憶體與速度夠用。

---

## 10. 需要的資源與決定

### 10.1 要從跑 Exp 2 的學弟妹（ronaldou 的機器）拿的東西

| 項目 | 為什麼需要 |
|---|---|
| **老師 checkpoint**（`/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/teachers/` 下 0.473 的 `.pt` 和 `.json`，確認是哪一個檔名） | 必要。重新訓練會得到不同的老師，Exp 2 的結果就不能沿用 |
| **Exp 2 的 24 個 run 目錄**（每個 `s{seed}-{arm}/` 的 `metrics.jsonl`、`run.json`，不需要 `final_actor.pt`） | 沿用 6 組、不重跑；`elapsed_seconds` 用來估時間 |
| **Exp 2 實際的啟動指令** | 確認 reward mode（圖標題是 sparse，程式預設是 `normalized_dense`）、max steps、有沒有改其他預設值 |
| **ManiSkill 環境的套件版本**（`/tmp2/ronaldou/Q_temperture/environments/maniskill3/bin/pip freeze`） | 在這台建一模一樣的環境（mani_skill、torch、sapien 版本） |

這台機器有 NVIDIA 的 Vulkan driver（`/usr/share/vulkan/icd.d/nvidia_icd.json`），ManiSkill 應該可以跑；環境建在 `/tmp2/kevinlien/` 下。

### 10.2 要你決定的事

1. **W&B**：Exp 2 記在 `Brasil_volleyball/RL-finalproject`。新的 run 要記在同一個地方（需要權限），還是只存本機（`WANDB_MODE=offline`）？
2. **分支**：照 §8.1 開 `ibrl_compare`，把 ManiSkill 的程式拿過來，可以嗎？
3. **和 Exp 3 第二階段同時跑**：建議可以同時跑（一個吃 GPU、一個吃 CPU），smoke 後再確認。

---

## 11. 限制（事先寫下）

- **IBRL、RLPD 都不是原版設定**：沒有 demo，IBRL 的「BC 老師」換成 RL 訓練的老師；RLPD 的離線資料是老師 rollout（含失敗的 episode），不是人類示範；RLPD 的 UTD 從 20 降到 0.125。這些是「在 Exp 2 的設定下最接近原方法的版本」，報告要寫清楚。
- IBRL 用 Exp 2 的 TD3 骨架，沒有 RED-Q 和 actor dropout。比較的是選擇規則，不是整個 IBRL 系統。
- 只有 3 個 seed，一個任務，一個老師（47.3%）。
- 沿用的 Exp 2 組是在另一台機器、另一張 GPU 上跑的；用 R50a 檢查（Q0），不一致時要重跑。
- $`p_0 = 0.6`$、$`\alpha = 0.02`$ 是在 FetchPush 上決定的，沒有針對 StackCube 調；這對我們不利，也正是要檢查的事。
- RLPD-M 的資料量從 E1 的結果反推，等於事先告訴 RLPD 正確的預算，對 RLPD 有利。

---

## 12. 進度與執行步驟（照順序做）

程式在分支 `ibrl_compare`。啟動器是 `experiments/maniskill_compare.py`，worker 沿用 `experiments/maniskill_exp2_run.py`（加了 `--mode ema|rlpd`、`--bootstrap`、`--demo-data`、`--offline-data`）。

| 步驟 | 內容 | 用 GPU？ | 狀態 |
|---|---|---|---|
| S0 | 從 `origin/exp2-execution-nodemo` 拿 Exp 2 的 ManiSkill 程式 | 否 | ✅ |
| S1 | 實作：`ema` 模式、IBRL bootstrap、RLPD、啟動器（只接受 GPU 1）、結果與圖 | 否 | ✅ |
| S2 | 環境 `scripts/setup_maniskill.sh` → `/tmp2/kevinlien/Q_temperture/environments/maniskill3` | 否 | ✅ |
| S3 | CPU 單元測試 7 個 | 否 | ✅ 7 passed |
| S4 | demo（200 條）與 BC 老師（45.9%），§4.1 | GPU 1 | ✅ |
| S5 | smoke：4 組 × seed 0 × 200k 步 | GPU 1 | ✅（結果見下） |
| S7 | 正式：IBRL-H、IBRL-S、E1、RLPD × seeds 0–2 × 5M（12 個 run，同時 3 個） | GPU 1 | ▶ 2026-12-12 09:26 開始 |
| S8 | 結果與圖 | 否 | 待做 |
| S9 | 視結果：R50、E1-B、E2/E3 | GPU 1 | 待定 |

### Smoke 結果（2026-12-12，seed 0，200k 步，GPU 1）

| 組 | SPS（3 個同時跑） | 200k 步成功率 | 老師執行比例 | bootstrap 選老師的比例 |
|---|---|---|---|---|
| IBRL-H | ≈ 1,400 | 0.38 | 0.64 | 0.45 |
| IBRL-S | ≈ 1,400 | 0.27 | 0.59 | 0.53 |
| E1 | ≈ 1,400 | 0.00 | 0.48（＝ 0.6 × 80% 非探測環境，學生還沒成功所以 $`p`$ 沒降） | — |
| RLPD | ≈ 800（單獨跑；eager 的 10-critic 更新，GPU 只用 8%） | 0.00 | 0 | — |

- 每個 worker 約 3 GB；4 個同時跑在 12 GB 的 GPU 1 上會 OOM，所以 `--max-concurrent 3`。
- 估計時間：TD3 組 5M 步約 1 小時，RLPD 約 1.7 小時；12 個 run 約 5–6 小時。

### 指令（全部在 GPU 1；腳本會檢查 `.env` 的 `SPRED_GPU_UUID` 是 GPU 1，否則拒絕執行）

```bash
cd ~/Q_temperture && git switch ibrl_compare

# S3（CPU）
scripts/run_maniskill_compare.sh test

# S4（已做；重做的話）
scripts/run_maniskill_compare.sh demos 200     # → demos/stackcube_rl_demos200.pt
scripts/run_maniskill_compare.sh bc 200        # → teachers/bc_demos200.pt

# S5 smoke
scripts/run_maniskill_compare.sh --seeds 0 --max-steps 200000 \
    --run-root /tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/smoke --max-concurrent 3

# S7 正式（預設 seeds 0,1,2、5M 步、4 組）；中斷後重下同一個指令，已完成的 run 會跳過
scripts/run_maniskill_compare.sh --validate-only --max-concurrent 3
nohup scripts/run_maniskill_compare.sh --max-concurrent 3 --status-interval 300 \
    > /tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/ibrl_compare_full.log 2>&1 &

# S8 結果與圖（CPU）
scripts/run_maniskill_compare.sh results --root /tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/ibrl-compare \
    --out assets/ibrl_compare
```

### 實作時的決定（補充 §3、§4）

- **EMA**：每輪結束（256 個環境同時在第 50 步結束）用 `infos["final_info"]["episode"]["success_at_end"]` 更新；非同步結束直接報錯。老師的「詢問次數」在 `ema` 模式只算實際執行的步。
- **IBRL 的 TD target**：兩個 critic 時，選中動作的 min-twin $`\bar Q`$ 就是 $`\bar Q(a^T)`$ 或 $`\bar Q(\tilde a)`$ 其中之一，所以直接 `where(use, Q_T, Q_L)`。soft 的溫度和執行時相同（`--temperature`）。
- **RLPD**：SAC、10 critics 取 2、LayerNorm、自動溫度；每次 critic 更新 128 線上 ＋ 128 離線；每 2 次 critic 更新做 1 次 actor ＋ 溫度更新（和 TD3 的 policy delay 一樣，所以 actor 更新次數也和其他組相同）。不用 CUDAGraph（eager），速度要在 smoke 量。
- **W&B**：讀 `.env` 的 `WANDB_MODE`、`WANDB_PROJECT`、`WANDB_ENTITY`（不再寫死學弟妹的 entity）；沒設時是 offline。
- **GPU 0 隔離**：SAPIEN 的 Vulkan 即使 `CUDA_VISIBLE_DEVICES` 只有 GPU 1，仍會在 GPU 0 開一個圖形 context。解法：`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`（CPU 的 lavapipe）＋ `render_backend="cpu"`；物理模擬仍是 GPU 1 的 CUDA。腳本和啟動器都會設定。
- **W&B**：腳本預設 `WANDB_MODE=offline`（`MANISKILL_WANDB_MODE` 可改），不受 `.env` 的 `WANDB_MODE=online` 影響。

## 13. StackCube 診斷：為什麼 IBRL 遠勝 E1，以及 E1-QB（2026-12-12）

512k 步的診斷 smoke（GPU 1；run root `artifacts/maniskill-stackcube/diag-smoke*`；程式 commit 2fc1276）。eval = 學生單獨評估。

| 組別（arm） | seed | eval 250k | eval 500k | 老師執行比例（最後） | 老師執行次數 | bootstrap 問老師次數 |
|---|---|---|---|---|---|---|
| IBRL-hard（Part A） | 0 / 1 | 0.48 / 0.59 | 0.85 / 0.91 | 0.80 | 512k | 約 16.6M |
| E1（Part A；s1 診斷） | 0 / 1 | 0.00 / 0.00 | 0.03 / 0.30 | 0.47 | 約 245k | 0 |
| IBRL 執行規則、不加 bootstrap（`d_hard_noboot`） | 0 | 0.00 | 0.00 | 0.45 | 512k | 0 |
| 隨機 80% 老師（`d_r80`） | 0 | 0.00 | 0.13 | 0.80 | 512k | 0 |
| E1 + 隨機 bootstrap（`e1b`） | 0 | 0.02 | 0.28 | 0.47 | 245k | 9.9M |
| E1 + IBRL hard bootstrap（`d_e1_hboot`） | 0 | 0.49 | 0.84 | 0.44 | 240k | 16.6M |
| E1 + IBRL soft bootstrap（`d_e1_sboot`） | 0 | 0.29 | 0.84 | 0.45 | 238k | 16.6M |
| **E1-QB**：hard bootstrap + 無雜訊探測（`d_e1_hboot_nf`） | 0 / 1 | **0.53 / 0.59** | **0.83 / 0.88** | **0.05 / 0.08** | **142k / 134k** | 16.6M |
| E1 + lazy bootstrap（`d_e1_lboot`，不多問老師） | 0 / 1 | 0.05 / 0.09 | 0.43 / 0.54 | 0.44 / 0.42 | 241k / 237k | **0** |
| E1 + lazy + 無雜訊探測（`d_e1_lboot_nf`） | 0 | 0.05 | 0.38 | 0.28 | 219k | 0 |
| E1 段落 50（整個 episode，`e1_k50`） | 0 | 0.00 | 0.00 | 0.50 | 246k | 0 |

**結論**
1. 差距幾乎全部來自 IBRL 的 TD-target bootstrap：下一個狀態的動作取 {目標 actor, 老師} 裡 Q 比較大的那個。E1 加上它就和 IBRL 一樣快；IBRL 只用執行規則、不加 bootstrap 是 0.00。
2. 原因：StackCube 是稀疏 reward 的多步驟任務。一般 TD3 的 target 用學生自己的下一個動作，學生一開始很差，所以 Q 學到「之後交給爛學生 → 不會成功」，E1 的 Q 在前 200k 步從 0.49 掉到 0.13，actor 沒有往成功方向的梯度。bootstrap 讓 critic 學「之後交給學生和老師中比較好的」，Q 至少是老師的價值（約 46% 成功），一開始就有訊號。
3. 誰來執行（Q-filter、段落、老師比例）幾乎沒影響；段落 10、混合、整個 episode 都沒有幫助。
4. E1 的探測有雜訊（高斯 + 20% 隨機動作），探測 EMA（0.08）遠低於評估（0.84），p 卡在 0.55；探測改用無雜訊 actor 後 EMA 0.90、p 降到 0.06。
5. FetchPush 上 HER 已經給了成功訊號，所以 bootstrap 幫助不大（E1 ≈ IBRL-soft），弱老師時甚至可能拖慢（C2）。

**E1-QB（提出的方法）**：老師有兩種用法——**執行**由 E1 的 EMA 排程決定（無雜訊探測，學生變好就退場）；**學習**用 IBRL 的 Q-max bootstrap。三種成本版本：
- **full**：每個 critic 更新的列都問老師（和 IBRL 一樣，約 16.6M 次；老師是便宜的網路時可以）。
- **cached**：老師固定且確定性，每個存進 replay 的狀態只問一次（最多約 522k 次）；訓練結果和 full 完全相同，不需要另外跑。
- **lazy**：只用 E1 已經執行過的老師動作，不多問；比 E1 好很多但比 full 慢（512k 時約 0.5）。

# ⚠️ 尚未完成（E1-QB 正式實驗）

> 5M 步 × seeds 0–2，arms `d_e1_hboot_nf, ibrl_hard, d_e1_lboot, e1, ibrl_soft`（15 個 run，一次 3 個，約 5.3 小時）。使用者已同意，原本排在 C1 之後，**21:37 因為 merge 暫停，還沒開始**。指令：
> `scripts/run_maniskill_compare.sh --arms d_e1_hboot_nf,ibrl_hard,d_e1_lboot,e1,ibrl_soft --seeds 0,1,2 --max-steps 5000000 --max-concurrent 3 --teacher $MANISKILL_OUTPUT_ROOT/teachers/bc_demos200.pt --demos $MANISKILL_OUTPUT_ROOT/demos/stackcube_rl_demos200.pt --run-root $MANISKILL_OUTPUT_ROOT/e1qb-compare --wandb-group maniskill-e1qb`
> 畫圖：`scripts/run_maniskill_compare.sh results --root $MANISKILL_OUTPUT_ROOT/e1qb-compare --out assets/ibrl_compare/stackcube_e1qb`
