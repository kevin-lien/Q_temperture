# 更難的任務：E1（EMA 老師排程）vs IBRL

> 狀態（2026-12-13 00:40）：**C2、C3、C5、C6 已完成**（C2、C3 結果在 §6，C5 在 §9.6，C6 在 §10.7）。**C1、C4 尚未完成**（見下面）。CPU 測試 31 個全過（`scripts/run_fetchpush_ibrl_compare.sh test`）。要跑的指令在 §7。接在 `roadmap_ibrl_compare.md` Part B（FetchPush）之後。

| 項目 | 狀態 |
|---|---|
| C1 PickAndPlace | ⚠️ **尚未完成**：21:37 暫停，seeds 0–1 跑到 400–530k／1M，seed 2 和 A0 沒跑 |
| C2 弱老師 | ✅ 完成 |
| C3 詢問預算 | ✅ 完成 |
| C4 段落執行 | ⚠️ **尚未完成**：程式和 StackCube smoke 完成，正式實驗暫停 |
| C5 IBRL soft vs Live BC vs E1（StackCube 弱老師） | ✅ 完成（§9.6） |
| C6 短段落：E1 段落 2、3、幾何平均 2（StackCube 弱老師） | ✅ 完成（§10.7） |
| C6-b PokeCube：E1、Live Q-filter BC、IBRL soft、PPO | ⏸️ **使用者停止**（seed 0 跑到 2.75M／6M，§11.5） |
>
> **GPU 規則（見 `CLAUDE.md`）：只用 GPU 1（`GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`），不碰 GPU 0，不同時用兩張。**

## 0. 目前知道的事（決定往哪裡走的依據）

| 任務 | 結果 | 讀法 |
|---|---|---|
| FetchPush（Part B，seed 0） | E1 到 90% 比 IBRL-soft 早 30k 步、比 IBRL-hard 早 140k 步；到 90% 時用的老師少約 20–25%；老師總用量只有 IBRL 的 40–50%；**詢問老師的次數少約 280 倍**（74k vs 20.8M） | E1 贏，主要靠「學生學會就撤掉老師」 |
| StackCube（Part A，seed 0） | IBRL 0.95–0.97，E1 0.84，RLPD 0.95（但起步最慢） | IBRL 贏 |

E1 在 StackCube 輸的原因（Part A 的分析）：
1. **每一步擲硬幣**決定誰執行，抓取、疊放這種需要連續好幾步正確的動作會被打斷。
2. 探測 episode 帶著 20% 完全隨機的動作，探測成功率被低估，p 降不下去。
3. IBRL 在 TD target 裡用老師的動作（bootstrap），價值傳得很快；E1 沒有。

所以「E1 大幅贏 IBRL」**不是任何任務都會發生**。下面的候選依「機制上預期 E1 的優勢會放大」排序，並把每一個的風險寫清楚。結果不能保證，判讀標準在開跑前定好（§3）。

## 1. 候選任務與設定

| 代號 | 內容 | 為什麼預期 E1 的優勢會放大 | 風險 | 新增工作 | 運算量（GPU 1） |
|---|---|---|---|---|---|
| **C1（主要的「更難任務」）** | **FetchPickAndPlace-v2**，SPReD-E 訓練的老師（取成功率約 50% 的快照），其他設定和 Part B 完全相同 | 比 FetchPush 難很多（SPReD 論文 1M 步：TD3 0.08、Q-filter 0.61、SPReD-E 0.89），學生一開始一定要靠老師；學會後老師就沒用了，E1 會撤掉，IBRL 會一直用 | 需要抓起來再移動，和 StackCube 一樣怕「每步擲硬幣」打斷動作。E1 可能反而輸 | config、訓練老師、挑快照 | 老師約 1.5 小時；9 個 run × 1M 步約 1.5–2 小時 |
| **C2（便宜，馬上能跑）** | FetchPush ＋ **弱老師**（`teachers/weak.npz`，18%） | 老師很差時，IBRL 前期 Q 還不準就照 Q 選、TD target 也會用到老師的爛動作；E1 用學生自己的成功率決定，學生一超過老師就撤掉 | Q-filter 也可能把爛的老師動作擋掉，差距不一定大 | 無（老師已有） | 9 個 run × 50 萬步約 1 小時 |
| **C3（老師很貴時的公平比較）** | FetchPush，**IBRL 和 E1 給同樣的老師詢問預算**（例如 E1 實際用的 74k 次）；IBRL 用完預算後只剩學生 | 實際上老師常常很貴（人、大型 VLA/LLM 策略、遠端 API）。IBRL 每一步都問、每次更新又問 2,048 次；E1 只在老師執行時才問。同預算下 IBRL 很快就用完 | 這個比較本來就對 E1 有利，報告時要寫明是「以老師詢問次數為成本」的比較 | IBRL 加詢問預算（約 20 行）；預算用完時 bootstrap 和執行都退回學生 | 6 個 run × 50 萬步約 1 小時 |
| C7（之後再考慮；原本叫 C4，後來叫 C5、C6，2026-12-13 改名） | 老師和環境不一致：老師在預設的 FetchPush 訓練，學生的環境物體較重或摩擦力不同 | 老師前期有用、後期是錯的；IBRL 一直用老師（執行 30–40%，TD target 也用），可能卡住；E1 會撤掉 | 要改 MuJoCo 的物理參數；Q-filter 可能擋掉 | 中 | 中 |

不建議現在做的：
- **FetchSlide**：最好的方法也只有 0.24，老師會很弱，訊號太少。
- **FetchStack2/3**：要 10M 步，每個 run 約 14 小時。
- **Shadow Hand**（Block、Egg、Pen）：太難，最好的方法 0.2–0.3（Block 例外，0.86）。
- **ManiSkill 更難的任務**：E1 的「每步擲硬幣」在 StackCube 就輸了，要先改善這一點再回去。

**建議順序**：C2 和 C3 先跑（不用新老師，各約 1 小時）；C1 的老師訓練可以和它們同時跑；老師好了再跑 C1。
C2 和 C3 **不能同時跑**：`exp3_adaptive.py` 每張 GPU 只允許一個 launcher（GPU lock），所以一個跑完再跑下一個。老師訓練不經過這個 launcher，可以和它們同時跑（CPU 會比較擠：老師用 32 個平行環境）。

## 2. C1 的設定（和 Part B 完全相同，只換任務和老師）

| 項目 | 設定 |
|---|---|
| 任務 | FetchPickAndPlace-v2，單一環境，50 步，sparse reward，HER（final） |
| 老師 | 用 repo 的 SPReD-E 和 `Demonstrations/Main/FetchPickAndPlace-v2.pkl` 訓練 1M 步、每 50k 步存一個快照；每個快照用 100 個 episode 評估，**挑成功率最接近 50% 的**（FetchPush 的 medium 是 54%）。也記下約 20% 的快照，之後做弱老師 |
| demo | 比較時三組都不用（和 Part B 一樣） |
| 學習器、γ、探索、更新頻率 | 和 Part B 相同：TD3（2 critic、256×2）、γ 0.98、高斯 0.1、每個 episode critic 2 次（batch 1024） |
| 長度 | **1M 步**（PickAndPlace 比 Push 慢；SPReD 論文也是看 1M） |
| 組別 | E1、IBRL-H、IBRL-S；另加 **A0（只有學生）** 一個 seed，確認這個任務學生自己真的學不會 |
| seeds | 0、1、2 |
| 評估 | 每 5,000 步 25 個 episode，只評估學生 |

**確認過的事**（2026-12-12，只用 CPU）：
- `Demonstrations/Main/FetchPickAndPlace-v2.pkl` 的格式和 FetchPush 一樣：5,000 筆、100 個 episode、state 25 維、action 4 維、goal 3 維；49% 的 episode 成功；48% 的目標在空中（PickAndPlace 本來就是約一半在空中）。sha256 `8bc4bc60…4535`。它和 FetchSlide 的檔案大小剛好一樣，但內容不同（hash 不同、Slide 的目標都在桌上）。
- 原本 `repro/config.py` 和 `repro/runtime-contract.json` 只接受 FetchPush-v2。現在改成只接受兩個任務，每個任務綁定自己的 demo 檔和 hash（`TASK_DEMOS`），拿別的任務的 demo 會被拒絕。FetchPush 的檢查完全不變。
- `scripts/train_teacher.sh` 會強制 W&B online，而且讓使用者指定 GPU 編號，所以另寫了 `scripts/train_pickandplace_teacher.sh`：只接受 GPU 1，預設 W&B offline。

## 3. 判讀標準（開跑前定好）

「**E1 大幅贏 IBRL**」的定義，以較好的那個 IBRL（曲線平均較高者）為對手，3 個 seed 都要成立：

1. **速度**：E1 到 90%（C1 若 90% 沒到，改用 80%）的步數比 IBRL 少 **30% 以上**；
2. **老師用量**：E1 到門檻時用的老師執行步數 **≤ IBRL 的一半**；
3. **最終表現**不比 IBRL 差超過 0.05（最後 5 次評估的平均）。

只有 1 和 2 成立就寫「用更少的老師學得更快」；只有 2 成立就寫「省老師但不比較快」；都不成立就照實寫 E1 在這個任務沒有優勢，並分析原因（例如每步擲硬幣）。

## 4. 步驟

| 步驟 | 內容 | 用 GPU？ | 狀態 |
|---|---|---|---|
| H-S0 | 寫這份 roadmap | 否 | ✅ |
| H-S1 | C2：`exp3_adaptive.py` 的 weak batch 4 = E1、IH、IS（merge 進 dev 後從 3 改成 4，因為 dev 的 3 是 E5、E6）；wrapper 可以傳 `--teacher` | 否 | ✅ |
| H-S2 | C3：`--teacher-query-budget`（執行和 bootstrap 共用；用完就退回學生），IHB/ISB 兩組，預算自動從 E1 算；測試 | 否 | ✅ |
| H-S3 | C2、C3 smoke（2 萬步）再正式 3 seeds | **GPU 1** | 待做（§7） |
| H-S4 | C1：PickAndPlace 的 config、只接受 GPU 1 的老師訓練 wrapper、挑快照的程式、檢查 demo 格式 | 否 | ✅ |
| H-S5 | C1：訓練 SPReD-E 老師 1M 步、評估所有快照、挑約 50% 的 | **GPU 1**（評估和挑選用 CPU） | 待做（§7） |
| H-S6 | C1：E1、IH、IS × 3 seeds ＋ A0 × 1 seed，1M 步 | **GPU 1** | 待做（§7） |
| H-S7 | 結果與圖：`results --teacher …` 自動選資料夾、步數、標題；C3 的兩組和 A0 會自動出現在表和圖裡 | 否 | ✅（程式） |

## 5. 限制

- 每個任務只跑 3 個 seed。
- 老師都是同一種方法（SPReD-E）訓練的；換成別種老師（BC、人）結論可能不同。
- C3 的「同詢問預算」是一種成本假設，不是 IBRL 原本的設定；報告時和 Part B 的「不限預算」結果並列。
- E1 的「每步擲硬幣」是已知弱點（StackCube）；C1 如果輸，下一步是做「整段交給老師」的 E1 版本，而不是調參數讓它贏。

## 6. 實作（2026-12-12）

### C3：IBRL 加老師詢問預算

- **一次詢問** = 老師在一個 (原始 state, goal) 給出一個動作。同一個輸入問第二次不用再付（快取最近 256 個）。
- `repro/teacher.py`：`BudgetedTeacher` 包住老師，執行和 bootstrap 共用同一個預算；`BootCache` 在每一列存進 replay 時，就付費問老師在 (next_state, 這一列的 goal) 的動作，存在 replay 的 `boot_action`／`boot_valid` 欄位。之後每次抽到這一列都直接讀，不再問。
- 每一步大約付 2 次：真實那一列的 bootstrap 1 次、HER 那一列（goal 換成 final）1 次；執行時要的 s_{t+1} 的答案就是上一列 bootstrap 已經問過的，不用再付（每個 episode 只有第一步要另外付）。測試確認一個 50 步的 episode 剛好付 101 次。
- 預算用完後：執行只用學生（`exec/teacher_budget_skipped_steps` 記步數），沒有答案的新列在 TD target 用一般的 TD3 target（`teacher_valid` 遮罩）。已經付過的舊列還是可以用老師的答案。
- 預算 = 同一個輸出資料夾裡 E1 在 50 萬步時 `exec/teacher_queries` 的平均（seeds 0–2），launcher 自動算（`QUERY_MATCHED`），寫在 campaign 檔的 `matched_schedules`。
- **預期**：E1 約用 74k 次，IBRL 每步約 2 次，所以大約 37k 步（全程的 7%）就用完。這是「以詢問次數為成本」這個假設下的必然結果，報告時要和 Part B 的不限預算結果並列。
- 不加預算時（Part B 的 IH/IS、E1），程式行為完全不變；舊的 9 個測試和 repo 原本的單元測試都通過。

**C3 結果（2026-12-12 18:02，3 seeds × 500k，加 `--eval-assisted`；預算 = E1 的 72.9k 次）**：`assets/ibrl_compare/fetchpush_c3/`（`fig_compare.png`、`fig_assisted.png`、`summary.md`）。

| 組別 | 平均成功率 | 到 90% 的步數（k） | 到 90% 的 seeds | 老師執行步數 N^T 總計（k） | 預算用完時（k 步） | 學生＋老師評估：到 90%（k） |
|---|---|---|---|---|---|---|
| E1（ours） | 0.729 ± 0.026 | **207 ± 21** | 3/3 | 72.9 | - | **202 ± 26** |
| IBRL soft（不限） | 0.706 ± 0.025 | 208 ± 26 | 3/3 | 187.1 | - | 213 ± 20 |
| IBRL hard（不限） | 0.504 ± 0.061 | 373 ± 29 | 3/3 | 138.7 | - | 353 ± 44 |
| IBRL soft，E1 預算 | 0.450 ± 0.077 | 407 ± 64 | 3/3 | 13.9 | 40, 40, 40 | 410 ± 31 |
| IBRL hard，E1 預算 | 0.118 ± 0.093 | 未達（500） | 0/3 | 5.3 | 40, 40, 40 | 未達（500） |

- 和預期一樣，IBRL 每步付約 2 次，40k 步（全程 8%）就用完 E1 的整個預算；之後只能用學生和已經快取的舊答案。
- 同樣的詢問次數下 E1 比 IBRL-soft 快 170–250k 步、比 IBRL-hard 快 270–310k（3/3 seeds）；IBRL-hard 在 500k 步內三個 seed 都沒到 90%。
- 這個結果只在「每次詢問老師都要付費」的前提下成立（例如人當老師）。老師是便宜的神經網路時，看 Part B 的不限預算結果（E1 和 IBRL-soft 打平）。

### C1：FetchPickAndPlace

# ⚠️ 尚未完成（C1）

> **2026-12-12 21:37 暫停**（要 merge 進 main）。seeds 0、1 跑到 E1 約 520–530k、IBRL 約 405–410k（目標 1M）；seed 2 和 A0 沒跑。Exp 2 的 run 不能續跑，下次要從頭重跑。中途結果（不是最終結果）：`assets/ibrl_compare/pickandplace_partial/`（`fig_partial.png`、`partial.md`）；中途 run 存在 `artifacts/pickandplace-ibrl-compare.paused-2137`。
>
> 中途看到的（2 seeds，未完成，只供參考）：E1 學生 0.87／0.96、老師使用率降到 4–7%；IBRL-soft 0.61／0.96；IBRL-hard 0.52／0.56。
>
> 已修好的問題：PickAndPlace 原本用 FetchPush 的評估 reset bank，第一次評估就失敗；改用 `repro/eval-bank-pickandplace.json`（commit 457012d）。
>
> **重跑指令**：`scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/pickandplace_medium.npz --arms E1,IH,IS --seeds 0,1,2 --max-concurrent 6 --eval-assisted`，接著 `--arms A0 --seeds 0 --max-concurrent 1`；畫圖 `scripts/run_fetchpush_ibrl_compare.sh results --teacher teachers/pickandplace_medium.npz`。

- `configs/fetchpickandplace.yaml`（老師訓練）＝ `configs/fetchpush.yaml` 只改任務、demo 檔與 hash、demo 成功率、實驗名稱。
- `configs/exp2/serial-pickandplace.yaml`（學生）＝ `configs/exp2/serial.yaml` 只改同樣幾項；測試確認 methods、shared、evaluation、stages 等設定和 FetchPush 完全相同（γ 0.98）。
- `exp3_adaptive.py`：老師檔名 `pickandplace_medium` → 用上面的學生 config、1M 步；batch 1 = E1、IH、IS，batch 2 = A0。
- `scripts/train_pickandplace_teacher.sh`：`smoke`／`full` 在 GPU 1 訓練（`--share-gpu`，可以和自己其他的 GPU 1 工作同時跑），快照用 CPU 評估 100 個 episode；`pick` 用 `experiments/pick_teacher.py` 挑最接近 50% 和 20% 的快照，複製成 `teachers/pickandplace_medium.npz`、`teachers/pickandplace_weak.npz`，紀錄寫在 `assets/ibrl_compare/pickandplace/teacher_pick.json`。

### C2：弱老師

- 學生設定和 Part B 完全相同，只換 `teachers/weak.npz`；輸出在 `fetchpush-ibrl-compare-weak`。

**C2 結果（2026-12-12 17:16，3 seeds × 500k，都加 `--eval-assisted`）**：`assets/ibrl_compare/fetchpush_weak/`（`fig_compare.png`、`fig_assisted.png`、`summary.md`）。

| 組別 | 平均成功率 | 到 90% 的步數（k） | 到 90% 時老師執行步數 N^T（k） | 老師總執行步數（k） | 學生＋老師評估：到 90%（k） |
|---|---|---|---|---|---|
| E1（ours） | 0.668 ± 0.022 | **238 ± 20** | **86.2 ± 1.8** | **89.6 ± 3.4** | **227 ± 8** |
| IBRL soft | 0.562 ± 0.045 | 322 ± 41 | 121.3 ± 11.4 | 179.3 ± 2.8 | 295 ± 23 |
| IBRL hard | 0.391 ± 0.056 | 438 ± 33 | 112.8 ± 9.4 | 129.4 ± 4.8 | 427 ± 43 |

- 弱老師（18%）下 E1 比兩種 IBRL 都快：E1 比 IBRL-soft 快 55–105k 步（3/3 seeds），比 IBRL-hard 快 150–240k（3/3）；用的老師也少（3/3）。中等老師時 E1 和 IBRL-soft 打平（207k vs 208k），老師變弱後 E1 的優勢變大。
- E1 的老師使用率在學生變好後降到 0；IBRL 一直用 25–36% 的老師，而且 TD target 有 28–39% 選老師的動作（推測：老師只有 18% 成功率，這些 bootstrap 可能反而拖慢學習；未單獨驗證）。
- 學生＋老師評估（D1）不改變排名。

## 7. 要跑的指令（只用 GPU 1；wrapper 拒絕 GPU 0）

```bash
# 0. CPU 測試（GPU 隱藏）
scripts/run_fetchpush_ibrl_compare.sh test

# C2：弱老師。smoke（2 萬步）→ 正式 3 seeds（9 個 run，最多同時 8 個）
scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/weak.npz --stage short \
  --run-root /tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare-weak/smoke
scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/weak.npz --seeds 0,1,2 --max-concurrent 8
scripts/run_fetchpush_ibrl_compare.sh results --teacher teachers/weak.npz

# C3：同詢問預算（C2 跑完後；要用 Part B 的 E1 seeds 0–2）
# smoke 用 Part B smoke 的 E1（2 萬步時 9,523 次）當預算
scripts/run_fetchpush_ibrl_compare.sh --arms IHB,ISB --stage short --seeds 0 \
  --run-root /tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare/smoke
scripts/run_fetchpush_ibrl_compare.sh --arms IHB,ISB --seeds 0,1,2 --max-concurrent 6
scripts/run_fetchpush_ibrl_compare.sh results          # E1、IH、IS、IHB、ISB 一起

# C1：老師（可以和 C2/C3 同時跑）
scripts/train_pickandplace_teacher.sh smoke            # 幾分鐘
scripts/train_pickandplace_teacher.sh full             # 1M 步，結束後自動用 CPU 評估所有快照
scripts/train_pickandplace_teacher.sh pick             # CPU：挑 ~50% 和 ~20%
# C1：學生（老師挑好之後）
scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/pickandplace_medium.npz --stage short \
  --run-root /tmp2/kevinlien/Q_temperture/artifacts/pickandplace-ibrl-compare/smoke
scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/pickandplace_medium.npz --seeds 0,1,2 --max-concurrent 6
scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/pickandplace_medium.npz --arms A0 --seeds 0 --max-concurrent 1
scripts/run_fetchpush_ibrl_compare.sh results --teacher teachers/pickandplace_medium.npz
```

## 8. C4：一次交給老師或學生「一段」（段落長度 1、10、1–10 混合）

# ⚠️ 尚未完成（C4）

> **正式實驗暫停**（使用者 2026-12-12 決定）。已完成：FetchPush 和 StackCube 的段落程式（commits bb7db92、2e119fd）、CPU 測試、StackCube 256k smoke（段落 1 和舊程式逐位元相同）。**沒跑**：FetchPush C4 smoke、兩個任務的正式 3-seed 實驗。
>
> 暫停原因：StackCube 上 IBRL 遠勝 E1，診斷後發現原因是 IBRL 的 TD-target bootstrap，不是執行方式；StackCube 診斷 smoke 裡段落 10、混合 1–10、整個 episode（50）都沒有幫助（512k 時 0.03、0.008、0.00）。接下來的方向是 E1-QB（E1 + Q-max 老師 bootstrap + 無雜訊探測），見 `roadmap_ibrl_compare.md` 的 StackCube 診斷與 E1-QB 計畫。

> 狀態（2026-12-12）：設計，等使用者確認後再實作。

### 8.1 假設

- **H1**：每一步都重新決定誰執行（現在的 E1 和 IBRL），老師和學生換來換去，**需要連續好幾步正確的動作（抓取、疊放）學不起來**。Part A（StackCube）E1 輸給 IBRL，原因之一就是每步擲硬幣（§0）。
- **H2**：一次固定交 10 步，老師有時做太多、學生自己做的機會變少。
- **H3（使用者的主要問題）**：段落長度在 1–10 之間**隨機混合**，會不會比只用 1 步或只用 10 步好很多。

### 8.2 已經知道的事（FetchPush，Exp 3）

FetchPush 上 Exp 3 已經比過段落長度（都是 5 個 seed）：固定 60% 機率時，**25 步一段比每步決定差**（曲線平均低 0.09，到 90% 慢 66k 步）；AEG 裡 **10 步比 25 步好、25 步比 50 步好**。所以 FetchPush 上預期「段落越長越差」，混合大概在 1 步和 10 步之間。FetchPush 的用途是**驗證程式**（結果應該和 Exp 3 的方向一致），真正要看 H1、H3 的是 StackCube。

### 8.3 段落怎麼定義（兩個任務共用）

- **段落**：在段落開始時決定這一段由老師還是學生執行，接下來 L 步都由同一方執行；episode 結束時段落也結束（不跨 episode）。
- **段落長度 L**（三種）：
  - `k1`：L = 1（就是現在的作法，對照組）
  - `k10`：L = 10
  - `mix`：每一段開始時從 {1, 2, …, 10} 均勻抽 L（平均 5.5）
- **誰執行（兩種規則，和現在一樣，只是改成每段決定一次）**：
  - **E1**：用目前的 p（EMA 規則不變），每段擲一次硬幣，機率 p 給老師。每段擲硬幣和段落長度無關，所以老師執行的步數比例期望值還是 p，和 k1 一樣。探測 episode（每 5 個一個）整個 episode 都是學生，不變。
  - **IBRL**：段落開始時用 online critic（兩個 Q 取小）比較老師和學生的動作，hard 選 Q 大的、soft 用 sigmoid 機率。決定後整段由同一方執行。TD target 的 bootstrap 不變（每一列各自比較）。
- **段落長度用獨立的隨機數產生器**，所以 `k1` 走新程式時，所有隨機數和現在完全一樣。FetchPush 的訓練已確認可以完全重現（§B9），所以「`k1` 走新程式的結果和 Part B 的 run 每一列都相同」可以當作程式正確的檢查。
- 記錄：老師執行比例、平均段落長度、段落長度分布、IBRL 段落中給老師的比例、老師詢問次數。

### 8.4 任務與組別

**任務 1：FetchPush（驗證用，和 Part B 完全相同的設定）**

| 組 | 誰執行 | 段落 | 說明 |
|---|---|---|---|
| E1-k1 | E1 | 1 | 對照組：**直接用 Part B 的 E1 seeds 0–2**（訓練可以完全重現，不用重跑） |
| IS-k1 | IBRL-soft | 1 | 對照組：直接用 Part B 的 IBRL-soft（FetchPush 上較好的 IBRL） |
| E1-k10 | E1 | 10 | 新跑 |
| E1-mix | E1 | 1–10 混合 | 新跑 |
| IS-k10 | IBRL-soft | 10 | 新跑 |
| IS-mix | IBRL-soft | 1–10 混合 | 新跑 |

4 組 × 3 seeds × 50 萬步，三組都加「學生＋老師」評估（`--eval-assisted`）。約 1.5 小時（最多同時 8 個）。

**任務 2：ManiSkill StackCube，弱老師 13.9%（和 `roadmap/exp2_stackcube_weak.md` 完全相同的設定）**

> 2026-12-12 21:30 使用者改成這個設定（原本是 Part A 的 BC 老師 45.9% ＋ 200 條 demo）。這個設定上 Q-filter hard/soft 會一直執行弱老師 32–40%、停在 0.65–0.77（隊友的 5-seed 結果），段落有沒有幫助比較看得出來。

| 項目 | 設定（和 `exp2_stackcube_weak.md` / `scripts/queue_maniskill_weak_3m.sh` 相同） |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`、`pd_ee_delta_pos`、**sparse reward**、**不放 demo** |
| 老師 | `teachers/stackcube_18pct.pt`（TD3 老師，驗證 512 episode：成功 13.9%、曾成功 47.3%） |
| 長度 | **3M 步** |
| 學習器 | TD3、256 個平行環境、UTD 0.125、batch 256、γ 0.9、lr 3e-4、LayerNorm critic、CUDAGraph |
| 探索 | 高斯 0.15 ＋ 20% 隨機動作（`--random-eps 0.2`） |
| 評估 | 每 50k 步、128 個 episode（64 個評估環境），只評估學生 |
| 隨機性 | seeds 0–2（隊友用 0–4） |

| 組 | 誰執行 | 段落 | 角色 |
|---|---|---|---|
| `e1_k1` | E1（EMA linear，p0 0.6） | 1 | 對照組 |
| `e1_k10` | E1 | 10 | 實驗組 |
| `e1_mix` | E1 | 1–10 混合 | 實驗組 |
| `qh_k1` | Q-filter hard（**不加** IBRL bootstrap，和隊友的 `hard` 相同） | 1 | 對照組 |
| `qh_k10` | Q-filter hard | 10 | 實驗組 |
| `qh_mix` | Q-filter hard | 1–10 混合 | 實驗組 |
| `qs_k1` | Q-filter soft T=0.2（不加 bootstrap，和隊友的 `soft` 相同） | 1 | 對照組 |
| `qs_k10` | Q-filter soft | 10 | 實驗組 |
| `qs_mix` | Q-filter soft | 1–10 混合 | 實驗組 |

- 對照組（k1）**要重跑**：隊友的 run 在另一台機器（`/tmp2/ronaldou`），這台讀不到，而且要用同一版程式。k1 的隨機數和每步決定的程式完全相同，所以 `qh_k1`、`qs_k1` 應該接近隊友的 `hard`（0.652 ± 0.096）、`soft`（0.770 ± 0.078），可以當檢查。
- 隊友圖上的其他組（Random 30/50/70%、Live Q-filter BC）只當參考線，不重跑。
- 9 組 × 3 seeds × 3M ＝ 27 個 run。實測速度：同時 3 個時每個約 1,300 steps/s（Part A：5M 跑 64 分鐘），一個 3M 的 run 約 38 分鐘，27 個約 **5.7 小時**（若改 5 seeds：45 個，約 9.5 小時）。VRAM 同時 3 個約 9.5 GB，不能和 C1 同時跑。
- 指令（GPU 1）：`scripts/run_maniskill_compare.sh --arms e1_k1,e1_k10,e1_mix,qh_k1,qh_k10,qh_mix,qs_k1,qs_k10,qs_mix --seeds 0,1,2 --max-steps 3000000 --max-concurrent 3 --no-demos --teacher teachers/stackcube_18pct.pt --run-root $MANISKILL_OUTPUT_ROOT/c4-weak --wandb-group maniskill-c4-weak`
- 判讀門檻改成 StackCube 0.6（弱老師下 hard 的最後成功率約 0.65）。

**第二批（看第一批結果再決定）**：如果 `mix` 贏，再加 `k5`（固定 5 步，平均長度和 mix 差不多）。這樣才能分辨贏的原因是「混合」還是「平均長度剛好比較好」。

### 8.5 判讀標準（開跑前定好）

- **主要指標**：只評估學生的成功率曲線、到門檻的步數（FetchPush 90%、StackCube 弱老師 60%）、最後 5 次評估的平均、老師執行步數 N^T；另外列出「學生＋老師」評估（§B9 的作法）。
- **「混合贏很多」**：同一個規則（E1 或 IBRL）裡，`mix` 到門檻的步數比 `k1` 和 `k10` **都少 20% 以上**，或最後 5 次平均**都高 0.05 以上**，3 個 seed 裡至少 2 個成立。
- **H1 成立**：StackCube 上 `k10` 或 `mix` 比 `k1` 好（同上標準）。
- **程式檢查**：FetchPush 的 `k1` 走新程式和 Part B 完全相同；FetchPush 上段落越長越差（和 Exp 3 一致）。如果 FetchPush 上 `k10` 大贏 `k1`，和 Exp 3 矛盾，要先查程式。

### 8.6 步驟

| 步驟 | 內容 | 用 GPU？ | 狀態 |
|---|---|---|---|
| C4-S0 | 寫這一節 | 否 | ✅ |
| C4-S1 | FetchPush：`repro/execution.py` 加 `--segment {1,10,mix}`（E1、hard/soft），launcher 加 4 組，結果腳本加段落指標，CPU 測試（k1 隨機數和現在相同、段落長度分布、episode 結束切段、老師比例期望值） | 否 | ✅ |
| C4-S2 | FetchPush smoke（2 萬步）：`k1` 走新程式和 Part B smoke 每一列相同；k10、mix 能跑 | GPU 1 | 待做 |
| C4-S3 | FetchPush 正式：4 組 × 3 seeds | GPU 1 | 待做 |
| C4-S4 | StackCube：`experiments/maniskill_core.py` 的 `choose()` 加段落（每個環境自己的段落計數器，GPU 上向量化），launcher 加 6 組，CPU 測試 | 否 | ✅ |
| C4-S5 | StackCube smoke（短跑，確認段落長度分布、老師比例、VRAM） | GPU 1 | ✅（Part A 設定 256k；弱老師設定的 9 組 `--no-demos` 已用 `--validate-only` 檢查） |
| C4-S6 | StackCube 弱老師正式：9 組 × 3 seeds × 3M（約 5.7 小時，同時 3 個） | GPU 1 | 待做 |
| C4-S7 | 結果與圖；決定要不要跑第二批（k5） | 否 | 待做 |

### 8.7 排程（只用 GPU 1）

- FetchPush 的 launcher 每張 GPU 只能跑一個，所以 C4 FetchPush 排在 C3、C1 學生之後。
- StackCube 用另一個 launcher，可以和 FetchPush 的 run 同時跑，但 VRAM 會很緊（3 個 StackCube 約 9 GB ＋ 8 個 FetchPush 約 2.5 GB，12 GB 的卡）。建議 StackCube 在 FetchPush 都跑完之後（例如晚上）再跑；或同時跑時 StackCube 只開 2 個。
- CPU：StackCube 的模擬在 GPU 上，CPU 負擔小；照樣每 5 分鐘回報，不超過 65%。

### 8.8 限制

- StackCube 的 E1 探測 episode 帶 20% 隨機動作（Part A 的已知問題），這次不改，才能和 Part A 比；所以 StackCube 的 E1 p 可能降不下去，段落的效果要在同一個 E1 規則裡比（k1 vs k10 vs mix），不要只看 E1 對 IBRL。
- 段落只改「誰執行」，不改學習（TD target、更新頻率都相同）。
- 每個任務 3 個 seed。

## 9. C5：IBRL soft vs Live Q-filter BC vs E1（StackCube 弱老師，k = 1）

> 狀態（2026-12-13 00:35）：✅ **完成**，9 個 run 全部 completed。結果在 §9.6。
>
> **22:53 改版（使用者要求）**：純 Q-filter soft（`qs_k1`，不加 bootstrap）換成**完整的 IBRL soft**（`ibrl_soft`：Q-filter soft T = 0.2 執行 ＋ soft TD-target bootstrap，和 `roadmap_ibrl_compare.md` Part A/B 的 IBRL soft 相同的 arm）。`qs_k1` seed 0 跑到約 1.6M 就停掉，部分結果留在 `$MANISKILL_OUTPUT_ROOT/c5-qs_k1-partial-s0`（1.45M 時 0.61，只當參考）。`lqbc`、`e1_k1` 的 seed 0 沒有中斷。

### 9.1 問題

在 `roadmap/exp2_stackcube_weak.md` 的弱老師（13.9%）StackCube 上，三種用老師的方式誰最好：
- **IBRL soft（T = 0.2）**：每一步用 critic 比較老師和學生的動作，用 sigmoid 機率決定誰執行（Q-filter）；**而且** TD target 的下一個動作也在目標 actor 和老師之間用同樣的 soft 規則選（bootstrap）。這是 IBRL 的兩個部分，和 ibrl_compare 相同。（隊友的 Q-filter soft 只有第一部分：0.770 ± 0.078。）
- **Live Q-filter BC**：永遠由學生執行；每一步問老師，把（狀態, 老師動作）放進標籤 buffer，actor loss ＝ RL 項 ＋ BC 項（λ1 = λ2 = 1），BC 只用 Q(老師) > Q(學生) 的標籤。隊友結果：最後 0.953 ± 0.016，最好。
- **E1（ours）**：EMA 排程，p0 = 0.6，每 5 個 episode 一個純學生探測，p = 0.6 ×（1 − EMA），每步擲硬幣決定老師執行。

### 9.2 設定（和 `exp2_stackcube_weak.md` 相同）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`、`pd_ee_delta_pos`、sparse reward、**不放 demo** |
| 老師 | `teachers/stackcube_18pct.pt`（驗證 512 episode：13.9%） |
| 長度 | 3M 步；seeds 0、1、2 |
| 學習器 | TD3、256 個平行環境、UTD 0.125、batch 256（BC batch 128）、γ 0.9、lr 3e-4、LayerNorm critic |
| 探索 | 高斯 0.15 ＋ 20% 隨機動作 |
| 評估 | 每 50k 步、128 個 episode，只評估學生 |

| 組（arm） | 誰執行 | 怎麼用老師 | 角色 |
|---|---|---|---|
| `ibrl_soft` | IBRL soft：Q-filter soft T = 0.2 執行 ＋ soft bootstrap | 執行 ＋ TD target | 對照組（IBRL，和 ibrl_compare 相同） |
| `lqbc` | 永遠學生 | BC 標籤（Q-filter 過濾），λ1 = λ2 = 1 | 對照組（隊友的 `bc`） |
| `e1_k1` | E1，每步決定（段落 1） | 執行，比例隨學生成功率下降 | 實驗組（ours） |

`e1_k1` 和 C4 的段落 1 對照組完全相同，之後 C4 可以直接用。所有組都**不放 demo**（這個任務的設定）；ibrl_compare 的 StackCube 有預放 200 條 demo，這裡沒有。

### 9.3 Smoke（自動檢查，過了才跑正式）

3 組 × seed 0 × 102,400 步（8 個 round），run root `$MANISKILL_OUTPUT_ROOT/c5-weak-smoke`：**全部通過**（老師比例 qs 0.47、lqbc 0、e1 0.48；BC loss 0.117）。IBRL soft 另跑 smoke（`c5-weak-ibrl-smoke`）：**通過**（老師比例 0.47、TD target 選老師 0.47）。檢查：三個 run 都 completed、有 50k 和 100k 的評估、loss 沒有 NaN、老師執行比例合理（`lqbc` = 0、`qs_k1` 在 0.2–0.7、`e1_k1` 在 0.3–0.6）、`lqbc` 有 BC loss。

### 9.4 正式

3 組 × 3 seeds × 3M ＝ 9 個 run，同時最多 3 個。實測速度：每個約 1,300 steps/s，一個 run 約 38 分鐘。改版後排程：`ibrl_soft` seeds 0–2 一次一個（run root `c5-weak-ibrl`）；`lqbc`、`e1_k1` seeds 1–2 在 seed 0 跑完後兩個一起（run root `c5-weak`）。預計 00:50 左右全部跑完。

```bash
# 只用 GPU 1（wrapper 拒絕 GPU 0）
scripts/run_maniskill_compare.sh --arms lqbc,e1_k1 --seeds 0,1,2 --max-steps 3000000 --max-concurrent 2 \
  --no-demos --teacher teachers/stackcube_18pct.pt --run-root $MANISKILL_OUTPUT_ROOT/c5-weak --wandb-group maniskill-c5-weak
scripts/run_maniskill_compare.sh --arms ibrl_soft --seeds 0,1,2 --max-steps 3000000 --max-concurrent 1 --allow-busy-gpu \
  --no-demos --teacher teachers/stackcube_18pct.pt --run-root $MANISKILL_OUTPUT_ROOT/c5-weak-ibrl --wandb-group maniskill-c5-weak
scripts/run_maniskill_compare.sh results --root $MANISKILL_OUTPUT_ROOT/c5-weak --seeds 0,1,2 --out assets/ibrl_compare/stackcube_c5
```
排程腳本：`artifacts/c5_chain.sh`（第一版）、`artifacts/c5b_chain.sh`（改版：IBRL soft smoke → 檢查 → 正式；另一邊等 seed 0 跑完再跑 seeds 1–2），狀態寫在 `artifacts/c5_chain.status`；GPU 0 監看：`artifacts/gpu0_watchdog_c5.sh`（只停自己 uid 的程式，紀錄在 `artifacts/gpu-watchdog.log`，跑完自己結束）。

### 9.5 判讀標準（開跑前定好）

- 指標：學生成功率曲線（trailing-5）、到 0.6 和 0.9 的步數、最後 5 次評估平均、曲線平均、老師執行步數 N^T、老師詢問次數（`lqbc` 每步都問老師）。
- **E1 贏**：E1 的最後 5 次平均比另一組高 0.05 以上，或到 0.6 的步數少 20% 以上，3 個 seed 裡至少 2 個成立。
- 檢查：`lqbc` 應該接近隊友的結果（0.953 ± 0.016；隊友 5 seeds，這裡 3 seeds）。IBRL soft 沒有隊友的對照（隊友的 soft 沒有 bootstrap）。
- 注意：Live BC 每一步都問老師（詢問次數 = 3M），E1 只在老師執行時問；比較時要並列「成功率」和「老師用量」。


### 9.6 結果（2026-12-13 00:35，3 seeds × 3M，全部 completed）

完整整理：`assets/ibrl_compare/stackcube_c5/summary.md`。圖和表：`assets/ibrl_compare/stackcube_c5/fig_c5.png`、`results.md`（`experiments/maniskill_c5_plot.py` 產生）。成功率是 trailing-5 平均。

![C5](../assets/ibrl_compare/stackcube_c5/fig_c5.png)

| 組 | 最後 5 次平均 | 曲線平均 | 到 0.6（s0／s1／s2） | 到 0.9（s0／s1／s2） | 最後老師執行比例 | 老師執行步數 N^T | 老師詢問次數 |
|---|---|---|---|---|---|---|---|
| E1（ours） | 0.922 ± 0.012 | 0.702 | **0.80／0.80／0.80M** | 2.40／1.45／1.40M | 0.18 | **0.81M** | **約 0.81M**（只在老師執行時問） |
| Live Q-filter BC | **0.944 ± 0.002** | **0.712** | 0.75／0.90／0.95M | **1.10／1.20／1.40M** | 0 | 0 | 3.0M（每步問，當 BC 標籤） |
| IBRL soft（Q-filter T=0.2 ＋ soft bootstrap） | 0.902 ± 0.027 | 0.630 | 0.90／0.85／0.90M | 2.90M／沒到／2.95M | 0.43 | 1.31M | 3.0M 執行 ＋ 約 98.5M（TD target） |

**和隊友結果對照（`exp2_stackcube_weak.md`，5 seeds）**
- `lqbc` 0.944 ± 0.002，隊友 0.949 ± 0.010：**一致**，代表環境、老師、學習器設定對得上。
- IBRL soft 0.902 ± 0.027，隊友純 Q-filter soft（沒有 bootstrap）0.771 ± 0.067：加上 bootstrap 高約 0.13，和 `roadmap_ibrl_compare.md` §13 的診斷一致（IBRL 強主要靠 TD-target bootstrap）。不同程式、不同 seed 數，只當參考。
- 老師執行比例：IBRL soft 0.43，隊友純 soft 0.40。

**用 §9.5 的標準判讀**
- **E1 vs Live Q-filter BC：E1 沒贏。** 最後 5 次平均低 0.01–0.03；到 0.6 的步數 E1 0.80M vs 0.75–0.95M，沒有少 20%。Live BC 到 0.9 也最快（平均 1.23M vs E1 1.75M）。
- **E1 vs IBRL soft：照標準不算贏**（只有 seed 1 最後 5 次平均高 0.063，1/3 成立；到 0.6 的步數少 6–11%，沒到 20%）。但 E1 的曲線平均較高（0.702 vs 0.630），到 0.9 早很多（1.75M vs 2.93M，IBRL seed 1 沒到），老師執行步數少 38%（0.81M vs 1.31M），老師詢問少約 100 倍。
- **老師用量**：在會讓老師執行的方法裡，E1 用老師最少；Live BC 老師從不執行，但每一步都要問老師（3M 次）。

**觀察**
- E1 的老師比例停在約 0.18，沒有降到 0（學生已經 0.92）。原因是已知的探測偏差：探測 episode 有探索雜訊，EMA 被壓低（`roadmap_ibrl_compare.md` §13），`--probe-noise-free` 可以修正，但 C5 沒有開（為了和 C4 的 `e1_k1` 相同）。
- IBRL soft 在 1.3–2.3M 平台停在約 0.80，最後 0.5M 才爬到 0.90；老師一直執行約 43%。推測：13.9% 的老師動作佔了將近一半的執行，拖慢學生（沒有驗證）。
- Critic Q（圖下排）：這個任務 E1 的 Q **沒有塌**，前 0.5M 和 IBRL 一樣往上（和 `roadmap_ibrl_compare.md` §13 強老師＋demo 的 StackCube 不同，那裡 E1 的 Q 從 0.49 掉到 0.13）。所以這裡 E1 不需要 bootstrap 救 Q。IBRL soft 的 Q 最後約 6.5，E1 和 Live BC 約 4.3，但 IBRL 成功率沒有比較高；推測是 TD target 在老師和學生之間用 Q 挑選造成的高估（沒有驗證）。TD target 選老師的比例從 0.48 降到 0.37，老師執行比例停在 0.43。
- 限制：只有 3 seeds；E1 和 Live BC 的差距（0.02）在 2 個 SD 左右，不夠下強的結論。

## 10. C6：老師一次示範幾步（E1 段落 1 vs 2 vs 3 vs 幾何平均 2；StackCube 弱老師）

> 狀態（2026-12-13 14:32）：✅ **完成**，smoke 通過（12:38），正式 9 個 run 全部 completed。結果在 §10.7。

### 10.1 假設

**H6**：有些技能需要老師連續做幾步才學得好（例如「夾住 → 抬起」）。每一步都重新決定老師或學生執行（段落 1）時，老師的動作被切碎，學生學得比較差；讓老師有時一次示範 2–3 步會比較好。

已經知道的事：段落太長會變差（StackCube E1 段落 50：500k 時 0.00；FetchPush 段落 25 比 1 差，§8.2）。C6 看的是**短段落**（2、3、平均 2）有沒有比 1 好。C4 看長段落（10、1–10 混合）；兩者合起來是一條「段落長度 vs 效果」的曲線。

### 10.2 為什麼先用 StackCube

- 是多階段任務：靠近 → 夾 → 抬起 → 對準 → 放下 → 鬆開（50 步內），「夾 → 抬起」需要連續幾步。
- 程式、老師、對照組都現成（C5 的 `e1_k1`、`lqbc`）；E1 到 0.6 的步數 3 個 seed 都是 0.80M，變異小，小差異看得出來。
- 缺點：不夠難，最後都在 0.90–0.94（天花板），所以主要看前段指標（10.5）。看到效果再換 PokeCube-v1（夾棍子 → 用棍子推方塊，工具使用；要先訓練老師）。

### 10.3 組別

| 組（arm） | 段落長度 L | 角色 | 來源 |
|---|---|---|---|
| `e1_k1` | 1（每步決定） | **對照組** | C5（`c5-weak`，seeds 0–2），不重跑 |
| `lqbc` | —（老師不執行，段落沒有意義） | 參考線（目前最好） | C5（`c5-weak`，seeds 0–2），不重跑 |
| `e1_k2` | 2 | 實驗組 | C6 新跑 |
| `e1_k3` | 3 | 實驗組 | C6 新跑 |
| `e1_geo2` | 幾何分布：P(L = l) ∝ 0.5^l，l = 1…10（50% 一步、25% 兩步、12.5% 三步…，平均約 2） | 實驗組 | C6 新跑 |

- 段落定義和 C4 相同（§8.3）：每段開頭擲一次硬幣，機率 p 給老師（p = 0.6 ×（1 − EMA），EMA 規則不變）；整段由同一方執行；episode 結束段落也結束。
- 段落長度用獨立的隨機數產生器，和誰執行無關，所以**老師執行比例的期望值和段落 1 相同**，差別只在老師是零散一步一步還是連續 2–3 步。
- 探測 episode（每 5 個一個）整個 episode 都是學生，不變。
- 為什麼不用 Live Q-filter BC 當對照：它的老師永遠不執行，「一次示範幾步」對它沒有意義。

### 10.4 設定（和 C5 完全相同）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`、`pd_ee_delta_pos`、sparse reward、**不放 demo** |
| 老師 | `teachers/stackcube_18pct.pt`（13.9%） |
| 長度、seeds | 3M 步；seeds 0、1、2 |
| 學習器 | TD3、256 個平行環境（＋64 評估）、UTD 0.125、batch 256、γ 0.9、lr 3e-4、LayerNorm critic |
| 探索 | 高斯 0.15 ＋ 20% 隨機動作 |
| 評估 | 每 50k 步、128 個 episode，只評估學生 |

### 10.5 判讀標準（開跑前定好）

- 主要指標（避開天花板）：到 0.3 和 0.6 的步數、前 1.5M 的曲線平均。另外列：到 0.9 的步數、最後 5 次平均、整條曲線平均、老師執行步數 N^T。
- **H6 成立**：`e1_k2`、`e1_k3`、`e1_geo2` 其中一組，到 0.6 的步數比 `e1_k1` 少 10% 以上，或前 1.5M 曲線平均高 0.05 以上，3 個 seed 裡至少 2 個成立（同 seed 編號配對）。
- **H6 不成立**：三組都在 `e1_k1` 的誤差內或更差（也是結論：StackCube 上每步交替不傷害學習）。
- 檢查：老師執行比例和 `e1_k1` 接近（差異不是來自老師用量）；平均段落長度約 2、3、2（`exec/segment_mean_length`，被 episode 結束切斷的段落會讓平均略短）。

### 10.6 步驟

| 步驟 | 做什麼 | 檢查 |
|---|---|---|
| S0 | 程式：`ActionSelector` 加 `geo2` 段落（`experiments/maniskill_core.py`）、`--segment geo2`（`maniskill_exp2_run.py`）、launcher 組別 `e1_k2`、`e1_k3`、`e1_geo2`（`C6_ARMS`）；CPU 單元測試（GPU 隱藏） | `scripts/run_maniskill_compare.sh test` 11/11 通過（新測試：段落 2、3 每段內不變；geo2 長度分布 0.5／0.25／0.125、平均約 2；老師比例和段落 1 接近） |
| S1 | Smoke：3 組 × seed 0 × 102,400 步，run root `c6-weak-smoke` | 自動檢查：completed、有 50k 和 100k 評估、loss 沒有 NaN、老師比例 0.3–0.6、平均段落長度 k2 1.8–2.05、k3 2.6–3.05、geo2 1.7–2.2 |
| S2 | 正式：3 組 × seeds 0、1、2 × 3M ＝ 9 個 run，同時 3 個，run root `c6-weak`（S1 通過才跑） | 9 個 run completed |
| S3 | 畫圖和整理：`experiments/maniskill_c6_plot.py` → `assets/ibrl_compare/stackcube_c6/`（`fig_c6.png`、`results.md`、`summary.md`），圖上加 C5 的 `e1_k1`（綠）和 `lqbc`（紫） | 用 10.5 判讀，寫進 §10.7 |

GPU：只用 GPU 1（wrapper 拒絕 GPU 0）。GPU 0 監看程式 `artifacts/gpu0_watchdog_c6.sh`：每 15 秒看一次，GPU 0 上如果出現**自己 uid** 的程式就馬上停掉；別人的程式不碰；紀錄在 `artifacts/gpu-watchdog.log`；跑完自己結束。預計時間：smoke 約 5 分鐘，正式 3 批 × 約 40 分鐘 ≈ 2 小時。

```bash
# 只用 GPU 1（wrapper 拒絕 GPU 0）
C="--no-demos --teacher teachers/stackcube_18pct.pt --wandb-group maniskill-c6-weak"
scripts/run_maniskill_compare.sh $C --arms e1_k2,e1_k3,e1_geo2 --seeds 0 --max-steps 102400 --max-concurrent 3 --run-root $MANISKILL_OUTPUT_ROOT/c6-weak-smoke
scripts/run_maniskill_compare.sh $C --arms e1_k2,e1_k3,e1_geo2 --seeds 0,1,2 --max-steps 3000000 --max-concurrent 3 --run-root $MANISKILL_OUTPUT_ROOT/c6-weak
CUDA_VISIBLE_DEVICES="" .envs/spred-fetchpush/bin/python experiments/maniskill_c6_plot.py
```
排程腳本：`artifacts/c6_chain.sh`（smoke → 檢查 → 正式），狀態寫在 `artifacts/c6_chain.status`。

### 10.7 結果（2026-12-13 14:32，3 seeds × 3M）

完整整理：`assets/ibrl_compare/stackcube_c6/summary.md`。圖和表：`fig_c6.png`、`results.md`（`experiments/maniskill_c6_plot.py` 產生）。

![C6](../assets/ibrl_compare/stackcube_c6/fig_c6.png)

| 組 | 最後 5 次平均 | 前 1.5M 曲線平均 | 到 0.6（s0／s1／s2） | 到 0.9（平均） | 最後老師比例 | N^T | H6（成立的 seed） |
|---|---|---|---|---|---|---|---|
| 段落 1（對照，C5） | 0.922 ± 0.012 | 0.486 | 0.80／0.80／0.80M | 1.75M | 0.18 | 0.81M | — |
| 段落 2 | 0.919 ± 0.029 | 0.474 | 0.80／0.85／0.75M | 1.98M | 0.17 | 0.77M | 0/3：不成立 |
| 段落 3 | 0.909 ± 0.008 | 0.449 | 0.85／0.85／0.85M | 2.18M | 0.18 | 0.81M | 0/3：不成立（3 個 seed 都較慢） |
| 幾何平均 2 | 0.921 ± 0.009 | 0.486 | 0.90／0.70／0.70M | 1.70M | 0.18 | 0.78M | 2/3：照標準成立，效果很弱 |
| Live Q-filter BC（參考，C5） | 0.944 ± 0.002 | 0.465 | 0.75／0.90／0.95M | 1.23M | 0 | 0 | — |

- **段落 2**：和段落 1 沒有差別。**段落 3**：3 個 seed 都較慢（到 0.6 晚 0.05M，前 1.5M 曲線平均低 0.025–0.046）。
- **幾何平均 2**：s1、s2 到 0.6 是 0.70M vs 0.80M（少 12.5%，只差兩個評估點），s0 反而晚 0.10M；3 個 seed 平均到 0.6 只快 4%，前 1.5M 曲線平均和最後 5 次平均都和段落 1 一樣。照事先定的標準算成立，但不算穩定的好處。
- 老師用量四組相同，差異不是來自老師用量。
- **結論**：StackCube 弱老師上，「老師一次示範 2–3 步」沒有穩定的好處；固定 3 步一致地稍慢。推測（沒有驗證）：StackCube 每個階段很短，或 13.9% 老師的連續動作品質不夠。要測組合技，下一步換技能分界更明顯的任務（PokeCube-v1）或更強的老師。

## 11. C6-b：PokeCube-v1（組合技任務）上的老師使用方式 ＋ PPO 對照

> 狀態（2026-12-13 16:52）：⏸️ **使用者決定放棄 PokeCube、改試別的任務，實驗停止**。seed 0 的三組 TD3 跑到 2.75M／6M；PPO 和 seeds 1–2 沒跑。部分結果在 §11.5。第一階段只跑 4 組（使用者指定）：E1（段落 1）、Live Q-filter BC、IBRL soft、PPO。段落 2／3／幾何平均 2 和「TD3 不用老師」之後再加。

### 11.1 為什麼用 PokeCube

PokeCube-v1（50 步）：夾起棍子 → 用棍頭對準方塊 → 推到目標 → 停穩。dense reward 也照這 4 個階段設計（夾到 4、對準 7、成功 10），是技能分界很清楚的組合技任務。

RPD 論文（Octo 老師，約 10%）的圖：PPO sparse 到 23M 步都約 0；PPO dense 23M 約 0.6；RPD sparse（PPO ＋ 老師）約 1M 開始爬、23M 約 0.6。所以 sparse PokeCube 不用老師幾乎學不起來，有老師才有機會。

### 11.2 設定（和 C5／C6 相同，除了任務和控制模式）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `PokeCube-v1`、**`pd_ee_delta_pose`**（動作 7 維；棍子初始方向固定，方塊隨機轉 ±30°，「對準」要求方向差 < 0.05 rad，`pd_ee_delta_pos` 不能轉手腕，所以改用 pose）、obs 54 維、**sparse reward**、**不放 demo** |
| 老師 | **`teachers/pokecube_17pct.pt`：512 episode 驗證成功 17.4%**（曾經成功 20.3%；夾到棍子 100%、對準 78.5%、方塊曾經到位 24.2%）。來源：dense reward（`normalized_dense`）TD3 訓練 6M 步（seed 42）的最佳 128-episode 評估（1.0M 步，13.3%）。原本計畫 25–45%，但這次訓練沒有任何評估進入這個範圍：1M 時最高 0.133，2M 以後成功率掉到約 0、return 停在約 33.5（推測卡在「夾住、對準、不推」的局部最佳，沒有驗證）。使用者決定直接用 17.4% 的老師（2026-12-13 16:10）；強度和 C5 的 StackCube 弱老師（13.9%）、RPD 的 Octo（約 10%）相近 |
| 長度、seeds | **6M 步**（所有組，包括 PPO）；seeds 0、1、2 |
| TD3 學習器 | 和 C5 相同：256 個平行環境（＋64 評估）、UTD 0.125、batch 256、γ 0.9、lr 3e-4、LayerNorm critic；探索 高斯 0.15 ＋ 20% 隨機動作 |
| PPO | `experiments/maniskill_ppo.py`，照 ManiSkill 的 state PPO baseline：512 個環境、每次 rollout 50 步（一個 episode）、8 epochs、32 minibatches、γ 0.8、GAE 0.9、lr 3e-4、clip 0.2、target KL 0.1、Tanh MLP 256×3；不用老師；episode 結束（時間到）用 V(最後觀測) bootstrap |
| 評估（所有組相同） | 每 50k 步、128 個 episode、只評估學生、不加雜訊（PPO 用平均動作）；同樣的評估 reset；另外記每個階段「曾經達到」的比例：`eval/is_peg_grasped_once`、`eval/is_peg_cube_fit_once`、`eval/is_cube_placed_once` |
| 資源 | 只用 GPU 1，同時 3 個 run；所有程式用 `taskset` 綁在 CPU 核心 0–9（20 個裡的 10 個，最多 50%） |

| 組（arm） | 學習器 | 怎麼用老師 | 角色 |
|---|---|---|---|
| `e1_k1` | TD3 | E1：p = 0.6 ×（1 − EMA），每步決定 | 實驗組（ours） |
| `lqbc` | TD3 | 永遠學生執行；BC 標籤用 Q-filter 過濾（λ1 = λ2 = 1） | 對照組（目前最好） |
| `ibrl_soft` | TD3 | Q-filter soft T = 0.2 執行 ＋ soft TD-target bootstrap（和 C5 相同） | 對照組（IBRL） |
| `ppo_sparse` | PPO | 不用老師 | 對照組（標準 RL、對應 RPD 論文的 PPO sparse） |

### 11.3 判讀

- 指標：成功率曲線（trailing-5）、到 0.1／0.3／0.6 的步數、曲線平均、最後 5 次平均、三個階段的「曾經達到」比例、老師執行步數 N^T、老師詢問次數。
- **E1 贏**（和 C5 相同的標準）：最後 5 次平均比另一組高 0.05 以上，或到 0.3 的步數少 20% 以上，3 個 seed 至少 2 個成立。
- **PPO 檢查**：照 RPD 論文，PPO sparse 6M 內應該接近 0；如果不是，代表我們的設定和論文不同，要寫出來。
- 之後加段落 2／3／幾何平均 2 時，用 §10.5 的 H6 標準（門檻 0.6 改 0.3，再加「到對準 0.5 的步數」）。

### 11.4 步驟

| 步驟 | 做什麼 | 過關條件（不過就停） |
|---|---|---|
| T0 | 程式：launcher 加 `--env-id`、`--control-mode`、`ppo_sparse` 組；`maniskill_ppo.py`；評估加 PokeCube 階段指標；老師 env 檢查；CPU 檢查 PokeCube（obs 54、動作 7、info 有三個階段） | CPU 測試 13/13 通過 |
| T1 | 訓練老師（GPU 1） | **沒過關**（最高 13.3%，沒有進入 25–45%）→ 使用者選用最佳 snapshot（512 episode：17.4%），T1 改成只檢查老師檔（15–50%、env／控制模式正確） |
| S1 | Smoke：4 組 × seed 0 × 102,400 步 | completed、有 50k／100k 評估、沒有 NaN、老師比例合理（e1 0.3–0.6、lqbc 0、IBRL 0.1–0.9、PPO 0）、有階段指標、IBRL 有 bootstrap、lqbc 有 BC loss |
| S2a | 正式 seed 0：4 組 × 6M | **可行性關卡**：3M 以前，有老師的三組至少一組 trailing-5 成功率 > 0.1；不過就不跑 seeds 1–2 |
| S2b | 正式 seeds 1、2 | 12 個 run 都 completed |
| S3 | 畫圖、整理：`assets/ibrl_compare/pokecube_c6b/`（`fig_c6b.png`、`results.md`、`summary.md`） | 寫進 §11.5 |

排程腳本：`artifacts/c6b_chain.sh`（T1 → 檢查 → S1 → 檢查 → S2a → 關卡 → S2b），狀態在 `artifacts/c6b_chain.status`。GPU 0 監看：`artifacts/gpu0_watchdog_c6b.sh`（只停自己 uid 在 GPU 0 上的程式，別人的不碰；每 10 分鐘在 `artifacts/gpu-watchdog.log` 記一行 GPU 和 CPU 使用率）。

```bash
# 只用 GPU 1（wrapper 拒絕 GPU 0）；CPU 綁在 0-9
taskset -c 0-9 scripts/run_maniskill_compare.sh teacher --env-id PokeCube-v1 --control-mode pd_ee_delta_pose \
  --reward-mode normalized_dense --target-success 0.35 --min-candidate-success 0.25 --max-candidate-success 0.45 \
  --stop-after-success 0.55 --max-steps 6000000 --out-dir $ARTIFACTS/maniskill-pokecube/teachers --tag pokecube_35pct
C="--no-demos --env-id PokeCube-v1 --control-mode pd_ee_delta_pose --teacher $ARTIFACTS/maniskill-pokecube/teachers/pokecube_35pct.pt \
   --wandb-group maniskill-c6b-pokecube --arms e1_k1,lqbc,ibrl_soft,ppo_sparse --max-concurrent 3"
taskset -c 0-9 scripts/run_maniskill_compare.sh $C --seeds 0 --max-steps 102400 --run-root $ARTIFACTS/maniskill-pokecube/c6b-smoke
taskset -c 0-9 scripts/run_maniskill_compare.sh $C --seeds 0,1,2 --max-steps 6000000 --run-root $ARTIFACTS/maniskill-pokecube/c6b
```

### 11.5 部分結果（停止時：seed 0、2.75M／6M；不完整，不做判讀）

圖和表：`assets/ibrl_compare/pokecube_c6b_partial/`（`fig_partial.png`、`partial.md`，`experiments/maniskill_c6b_plot.py` 產生）；老師訓練曲線 `teacher_progress.png`。run root：`$ARTIFACTS/maniskill-pokecube/c6b`（`run.json` 狀態 `stopped_by_user`）。

| 組（seed 0） | 成功率（trailing-5） | 到 0.1 | 到 0.3 | 夾到棍子 | 對準 | 方塊曾經到位 | 老師執行比例 | critic Q（2M 時） |
|---|---|---|---|---|---|---|---|---|
| E1 | 0.03（1.25M 起到 0.15，1.7M 掉回 0） | 1.25M | — | 0.02 | 0.00 | 0.07 | 0.48（p 卡在 0.6） | 0.02 |
| Live Q-filter BC | 0.12（一直在 0.1–0.16） | 0.30M | — | 1.00 | 0.63 | 0.13 | 0 | 0.04 |
| IBRL soft | **0.63**（2.0M 0.55 → 2.45M 0.42 → 2.75M 0.63） | 0.35M | 0.85M | 0.81 | 0.36 | 0.72 | 0.71（一直上升） | 3.3 |
| PPO | 沒跑 | | | | | | | |

觀察（只有 1 個 seed、不到一半，不能下結論）：
- 和 StackCube 診斷（`roadmap_ibrl_compare.md` §13）相同的現象：E1 和 Live BC 的 critic Q 一直接近 0（sparse reward，學生自己幾乎不成功），只有 IBRL 的 TD-target bootstrap 讓 Q 上升（3.3），學生才超過老師。
- E1 的探測 EMA 約 0，p 一直是 0.6（老師比例 0.48），沒有撤掉老師的機會。
- Live BC 學會了老師的前兩個階段（夾 100%、對準約 60%），成功率卻停在老師以下。
- 可能的捷徑：E1 的「方塊曾經到位」比「夾到棍子」高（例如 1.6M：0.26 vs 0.17），推測有些成功沒用棍子、直接推方塊（沒有驗證）；PokeCube 的成功條件不檢查有沒有用棍子。
- 老師只有 17.4%（25–45% 的老師訓練沒成功，TD3 在 2M 後卡在局部最佳）。
- 如果之後要回來：先加 E1-QB（hard bootstrap ＋ noise-free 探測），它在 StackCube 上解決了同樣的 Q 崩塌。

