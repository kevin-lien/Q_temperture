# 更難的任務：E1（EMA 老師排程）vs IBRL

> 狀態（2026-12-12）：C1、C2、C3 的程式都寫好了，CPU 測試 24 個全過（`scripts/run_fetchpush_ibrl_compare.sh test`），**還沒在 GPU 上跑**。要跑的指令在 §7。接在 `roadmap_ibrl_compare.md` Part B（FetchPush）之後。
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
| C4（之後再考慮） | 老師和環境不一致：老師在預設的 FetchPush 訓練，學生的環境物體較重或摩擦力不同 | 老師前期有用、後期是錯的；IBRL 一直用老師（執行 30–40%，TD target 也用），可能卡住；E1 會撤掉 | 要改 MuJoCo 的物理參數；Q-filter 可能擋掉 | 中 | 中 |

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
| H-S1 | C2：`exp3_adaptive.py` 的 weak batch 3 = E1、IH、IS；wrapper 可以傳 `--teacher` | 否 | ✅ |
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

### C1：FetchPickAndPlace

- `configs/fetchpickandplace.yaml`（老師訓練）＝ `configs/fetchpush.yaml` 只改任務、demo 檔與 hash、demo 成功率、實驗名稱。
- `configs/exp2/serial-pickandplace.yaml`（學生）＝ `configs/exp2/serial.yaml` 只改同樣幾項；測試確認 methods、shared、evaluation、stages 等設定和 FetchPush 完全相同（γ 0.98）。
- `exp3_adaptive.py`：老師檔名 `pickandplace_medium` → 用上面的學生 config、1M 步；batch 1 = E1、IH、IS，batch 2 = A0。
- `scripts/train_pickandplace_teacher.sh`：`smoke`／`full` 在 GPU 1 訓練（`--share-gpu`，可以和自己其他的 GPU 1 工作同時跑），快照用 CPU 評估 100 個 episode；`pick` 用 `experiments/pick_teacher.py` 挑最接近 50% 和 20% 的快照，複製成 `teachers/pickandplace_medium.npz`、`teachers/pickandplace_weak.npz`，紀錄寫在 `assets/ibrl_compare/pickandplace/teacher_pick.json`。

### C2：弱老師

- 學生設定和 Part B 完全相同，只換 `teachers/weak.npz`；輸出在 `fetchpush-ibrl-compare-weak`。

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
