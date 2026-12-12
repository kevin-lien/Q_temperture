# 更難的任務：E1（EMA 老師排程）vs IBRL

> 狀態（2026-12-12）：計畫，尚未實作。接在 `roadmap_ibrl_compare.md` Part B（FetchPush）之後。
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

**建議順序**：C2 和 C3 先跑（不用新老師，約 1 小時，可以同時跑）；同時訓練 C1 的老師；老師好了再跑 C1。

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

**要先確認的事**：
- PickAndPlace 的 demo 檔格式和 FetchPush 一樣（老師訓練用）。
- 訓練程式裡只有錯誤訊息寫到 FetchPush（`repro/train.py`）；寫死 FetchPush 的地方在 S1 檢查（`repro/checks.py`、`repro/s1_checks.py`）和分析腳本，訓練時不會跑。
- `scripts/train_teacher.sh` 會強制 W&B online，且讓使用者指定 GPU 編號，所以另寫一個只接受 GPU 1、預設 offline 的版本。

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
| H-S1 | C2：`exp3_adaptive.py` 加 `--teacher teachers/weak.npz` 的 E1、IH、IS（已有的組，換老師即可） | 否 | 待做 |
| H-S2 | C3：IBRL 加詢問預算 `--teacher-query-budget`（執行和 bootstrap 共用；用完就退回學生），測試 | 否 | 待做 |
| H-S3 | C2、C3 smoke（2 萬步）再正式 3 seeds | **GPU 1** | 待做 |
| H-S4 | C1：PickAndPlace 的 config、只接受 GPU 1 的老師訓練 wrapper、檢查 demo 格式 | 否 | 待做 |
| H-S5 | C1：訓練 SPReD-E 老師 1M 步、評估所有快照、挑約 50% 的 | **GPU 1** | 待做 |
| H-S6 | C1：E1、IH、IS × 3 seeds ＋ A0 × 1 seed，1M 步 | **GPU 1** | 待做 |
| H-S7 | 結果與圖（沿用 `experiments/fetchpush_ibrl_compare_results.py`，加 `--steps 1000000`、任務名稱） | 否 | 待做 |

## 5. 限制

- 每個任務只跑 3 個 seed。
- 老師都是同一種方法（SPReD-E）訓練的；換成別種老師（BC、人）結論可能不同。
- C3 的「同詢問預算」是一種成本假設，不是 IBRL 原本的設定；報告時和 Part B 的「不限預算」結果並列。
- E1 的「每步擲硬幣」是已知弱點（StackCube）；C1 如果輸，下一步是做「整段交給老師」的 E1 版本，而不是調參數讓它贏。
