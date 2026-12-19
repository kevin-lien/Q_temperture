# EXP_B7 很少的 demo（25、10 條）：同一批 demo 訓練 MLP 老師、也放進 replay，IBRL 會不會學不起來，而 E1、LQBC 學得起來？StackCube

> 2026-12-15 20:50 使用者要求，插隊實驗，Claude 自己設計、執行、看結果並調整 demo 數量。
> launcher：`scripts/run_exp_b7.sh`；結果：`results/EXP_B7/`；原始資料：`runs/tmp2/EXP_B7/`。

## 0. 為什麼做 B7

- **IBRL 很依賴 replay 裡的 demo。**
  - exp5（隊友）StackCube BC-25 老師、replay 不放 demo、3M：IBRL soft 0.00，LQBC 0.76，E1 0.51。
  - EXP_B4 插隊 67（老師 0.35，不放 demo）：IBRL soft 1M 只有 0.03。
  - EXP_B6 試驗（老師 0.54，不放 demo）：IBRL soft 525K 仍 0–0.03，E1 625K 已 0.68。
- **但完全不給 demo 對 IBRL 不公平**：IBRL 論文的設定是同一批 demo 拿來訓練 BC 老師、也放進 replay。
- **demo 夠多時大家都一樣**：EXP_B5（50 條 demo、flow 老師 0.09）IBRL soft 0.730、E1 0.773、LQBC 0.702；EXP_B4（100 條）0.79–0.85。
- 所以 IBRL 從「學得起來」變成「學不起來」的 demo 數量在 0 到 50 條之間。B7 找這個範圍，看我們的方法在那裡是否還學得起來。

## 1. 問題與假設

**問題：** 照 IBRL 論文的設定（同一批 N 條 demo 訓練 BC 老師、也放進 replay），但 N 很少時，IBRL 是否學不起來，而 E1、LQBC 仍學得起來？

- **H1：** 存在一個 N（≤ 25），IBRL soft 的學生 AUC ≤ 0.30，而 E1 或 LQBC 至少高 0.20。
- **H2：** 這個差距在 3 個 seed 都成立（先跑 seed 0，成立後才補 seed 1、2）。
- 希望 N 越少越好，但老師還要「有東西可以學」：老師至少成功 0.05，或曾成功（success_once）明顯大於 0。

## 2. 老師（B7-1）

- **資料：** `stackcube_rl_demosN.pt`，200 條 demo 的前 N 條（和 50／75／100／135 條的檔案同一種切法）。N = 25（1,227 步）、10（約 490 步）。
- **網路和配方：** IBRL 的 MLP BC（和 exp5 的 BC-25/BC-50 老師、`bc_demos200.pt` 相同）：3 × 1024、ReLU、dropout 0.5（只在訓練時）、tanh、lr 1e-4、batch 256、grad clip 100。程式：`experiments/bc_teacher.py`。
- **訓練：** 在 CPU 上（GPU 藏起來）40K 步，每 1K 步存一個快照（到 20K），之後 30K、40K。demo 很少時 BC 很快就過擬合，所以不跑 exp5 的 200K。
- **挑選（和 B4／B6 不同）：** 不設範圍，取**成功率最高**的快照（`exp_b4_teacher.py select --best`）。每個快照 128 回合掃描，最高的再用 512 回合確認。
- 老師檔案：`teachers/stackcube_mlpbc_demosN_pXX.pt`（XX＝成功率百分比）。

## 3. 組別：3 組 × N × seed

共同設定和 EXP_B4／B5 完全相同（學習器 B）：TD3 式 twin critic，2 × 256，γ 0.99，n-step 3，UTD 0.5，lr 1e-4，探索噪音 0.1，256 個訓練環境，1M 步，每 25K 步評估 128 回合（學生單獨），最後 512 回合。replay 一開始放同樣的 N 條 demo。

| 組 | arm | 誰執行 | TD target 在 s′ 用誰 | actor loss | 角色 |
|---|---|---|---|---|---|
| A IBRL soft | `ibrl_soft` | P(老師) = σ(10 ΔQ / Q_max) | Q soft | −Q | 對照組 |
| F E1（ours） | `e1` | p = 0.6 (1 − EMA)，EMA 用學生探測的成功率更新 | 只用學生 | −Q | 實驗組 |
| G LQBC（ours 的對照，Q 過濾 BC） | `lqbc` | 永遠學生 | 只用學生 | −Q ＋ Q 過濾的 BC | 實驗組 |

## 4. 步驟與排程（全部是插隊實驗）

1. **B7-1 老師**：N = 25、10 兩個老師在 CPU 上同時訓練（約 10 分鐘），再各占一個 GPU-1 位子挑快照（約 5 分鐘）。
2. **B7-2 第一輪**：seed 0，順序 N = 25 的 3 組 → N = 10 的 3 組，共 6 個 run。每個 run 用插隊旗標拿下一個空位，不停掉任何正在跑的 run。3 個一起跑時每個約 40 分鐘，所以約 1.5 小時。
3. **B7-3 Claude 看結果、決定下一輪**（事先定好的規則）：

| 第一輪的結果 | 下一輪 |
|---|---|
| 某個 N 達到 H1（IBRL ≤ 0.30，我們的方法至少高 0.20） | 取達到 H1、而且老師 ≥ 0.05 的最小 N，補 seed 1、2（6 個 run，seed-major） |
| N = 25、10 時 IBRL 都學得起來（> 0.30） | 減少 demo：N = 5（必要時 3） |
| N = 25 時 IBRL 學得起來、N = 10 時三組都學不起來（都 < 0.10） | 取中間：N = 15 |
| 兩個 N 三組都學不起來 | 增加 demo：N = 40；並檢查老師是否太爛 |

## 5. 指標

- **主要：** 學生單獨的成功率（不加噪音），AUC＝50K–1M 每次評估的平均；到 0.5、0.8 的步數；最後 512 回合。
- **老師用量：** 老師執行比例隨時間的變化、執行和查詢老師的總次數。
- **老師本身：** 一次一個動作的成功率（512 回合）、success_once。
- 結果圖和表：`python experiments/exp_b_results.py b7`。

## 6. 風險

- N = 10 的 MLP 老師可能幾乎 0 成功，那就談不上「有東西可以學」。這時以 N = 25 為主，或改用 N = 15。
- 只有 seed 0 時的差距可能是運氣，所以達到 H1 後一定要補 seed 1、2。
- 插隊旗標會讓 EXP_B6 的排程（學習器試驗第 4 個 run 和正式 36 個 run）往後延，B6 正在跑的 run 不受影響。

## 7. Progress notes

- 2026-12-15 20:54：第一輪開始（`scripts/run_exp_b7.sh run "25 10" "0"`），N = 25、10 的老師在 CPU 上訓練中。
- 2026-12-15 21:18–21:24：兩個老師在 CPU 上訓練完（40K 步），但挑快照時失敗：merge 進來的 `maniskill_core.py` 要 import `repro.jsrl`，launcher 的程式快照沒有 `repro/`。所有 `scripts/run_exp_b*.sh` 的快照都改成一起複製 `repro/`。B6 正在跑的 run 用 19:46 的快照，不受影響。
- 22:11：重新開始。順序改成「挑 N = 25 的老師 → 開始 N = 25 的 3 個 run → 挑 N = 10 的老師 → N = 10 的 3 個 run」，25 條的 run 不用等 10 條的老師。
- 22:32：N = 25 的老師挑好：最好的快照 30K 步，成功率只有 0.004（512 回合），幾乎不能模仿。23:22：N = 10 的老師 13K 步，0.002。**MLP BC 在 ≤ 25 條 demo 時學不出有用的老師。**
- 23:24 **N = 25、seed 0 結果**（學生 AUC 50K–1M／最後 512 回合／到 0.5 的步數）：IBRL soft 0.142／0.73／950K；E1 0.341／0.91／700K；LQBC 0.355／0.93／700K。
  - 達到 H1 的 AUC 條件（IBRL ≤ 0.30，我們的方法高 0.20–0.21），但 IBRL 不是學不起來，而是慢約 250K 步；到 1M 時 0.73 vs 0.91–0.93。
  - 原因很清楚：IBRL soft 整段訓練有 47–50% 的步數交給幾乎 0 成功的老師（σ(10ΔQ/Q_max) 在 ΔQ ≈ 0 時是擲硬幣），E1 從 450K 起把老師比例從 0.48 降到 0.06，LQBC 從不執行老師。
- 23:26 **第二輪（偏離 §4 的規則）**：§4 要求「老師 ≥ 0.05 的最小 N」，但 25、10 都沒有。所以：
  1. N = 25 補 seed 1、2，看差距是否穩定（H2）；
  2. 同時在 CPU 上訓練 N = 40、50 的老師，seed 0 用其中第一個成功率 ≥ 0.05 的 N（都不到就用 50），看老師「可以模仿」時差距還在不在。
  - 指令：`scripts/run_exp_b7.sh jobs "25:1 pick:40,50:0 25:2"`（新的 job-list 模式，等第一輪最後一個 run 開始後才拿 GPU）。
  - 修正：舊的 chain 在挑老師和兩次 start 之間會放下插隊旗標，B6 在 23:20、23:23 趁空拿了兩個位子。新模式整條 chain 都舉著旗標，B7 的 chain 之間用 `slot.lock` 排隊。

## 8. 新計畫（v2，2026-12-15 23:50，使用者指定）

- **只跑 B7**：B3–B6 都暫停（表格在 `results/running_storage.md`）。
- **N = 10、25、50**（不跑 40），每個 N 都跑 seed 0、1、2，三組 IBRL soft／E1／LQBC，共 27 個 run，每個 1M 步。
- **只有老師是插隊實驗**（CPU 訓練＋GPU 挑最好的快照）；RL run 是一般排程。
- **排程（seed-major）**：老師 N = 50 → seed 0：N = 50 → seed 1：N = 10、25、50 → seed 2：N = 10、25、50。seed 0 的 N = 25 已跑完、N = 10 在跑。
  - 指令：`scripts/run_exp_b7.sh jobs "T50 50:0 10:1 25:1 50:1 10:2 25:2 50:2"`（23:50 開始）。
  - 舊的第二輪 chain（N = 25 seed 1、2 ＋ 40／50 選一個）在開始任何 GPU run 前用 PID 停掉；N = 40 的老師已在 CPU 訓練完，但不使用。
- **running.md 編號**：147–149 老師（N = 25、10、50），150–176 run（seed → N = 10、25、50 → 組）。
- **圖**：`python experiments/exp_b_results.py b7` 產生 `results/EXP_B7/partial/fig_d10.png`、`fig_d25.png`、`fig_d50.png`（左：學生單獨成功率；右：老師執行的步數比例）；running 頁的 `running_fig_b7.png` 是 2 × 3 同樣內容。
- 23:55 加一組 **N = 20**（seed 0、1、2），排在 176 之後：老師 177（插隊，CPU 訓練中）、run 178–186。chain 重開：`scripts/run_exp_b7.sh jobs "T50 50:0 10:1 25:1 50:1 10:2 25:2 50:2 T20 20:0 20:1 20:2"`（舊的 404442 還沒開始任何 GPU run 就用 PID 停掉）。
- 預計完成時間用實測的時間估（3 個一起跑：IBRL soft 約 46 分鐘、E1／LQBC 約 36 分鐘），running.md 每一列都有；全部約 12-16 06:50 跑完。
- 00:03 **插隊：exp5 參數版本**（N = 25，同一個 25 條 demo 老師，三組，seed 0、1、2，第 187–195 列）：γ 0.9、n-step 1、UTD 0.125（每 8 步更新一次）、lr 3e-4、256 envs、1M 步。指令 `scripts/run_exp_b7.sh x5 25 "0 1 2"`，資料夾 `runs/tmp2/EXP_B7/d25_x5/`。n-step 使用者沒指定，用 1（和 B6 的對照設定 C 一樣）。
- 00:04 **插隊：純 TD3**（arm `noteach`：25 條 demo 在 replay、完全不用老師、學習器和 153–155 一樣，seed 0、1、2，第 196–198 列），排在 exp5 參數版本之後。指令 `scripts/run_exp_b7.sh td3 25 "0 1 2"`。這是隊友建議的對照：如果純 TD3 和 E1／LQBC 一樣好，差距就只是「IBRL 被爛老師拖累」。
- 00:06 **使用者要求 seed 0 優先**：三條 chain（主排程、x5、td3）在開始任何 run 前用 PID 停掉，換成一條：
  `scripts/run_exp_b7.sh jobs "x5:25:0 td3:25:0 T50 50:0 T20 20:0 x5:25:1 td3:25:1 10:1 25:1 50:1 20:1 x5:25:2 td3:25:2 10:2 25:2 50:2 20:2"`。
  N = 20 的老師在 CPU 上繼續訓練（沒停）。插隊：老師、exp5 參數和純 TD3 的 seed 0。seed 0 全部約 02:30 跑完，全部約 09:25。
- 01:00 **seed 0、N = 25 五組齊了**（學生 AUC 50K–1M／最後 512 回合）：
  - 學習器 B：IBRL soft 0.142／0.73；E1 0.341／0.91；LQBC 0.355／0.93；**純 TD3（demo 在 replay、不用老師）0.191／0.77**。
  - exp5 學習器（γ 0.9、n-step 1、UTD 0.125、lr 3e-4）：IBRL soft 0.000／0.00；**E1 0.133／0.64**；LQBC 0.011／0.02。
  - 讀法（n = 1）：純 TD3 介於 IBRL 和我們的方法之間 → IBRL 被爛老師拖慢一點（0.14 vs 0.19），而 E1／LQBC 比不用老師還好（0.34–0.36 vs 0.19）。換成 exp5 學習器時只有 E1 在 1M 內學起來。等 seed 1、2。
- 00:32 N = 50 的老師：40K 步快照，成功率 0.059（第一個 ≥ 0.05）。
- 02:08 **seed 0 全部跑完**（學生 AUC 50K–1M／最後 512 回合，n = 1）：
  - N = 10：三組都 0。N = 20：三組都 ≈ 0（IBRL 0.004／0.01，E1 0.007／0.07，LQBC 0.006／0.01）。
  - N = 25：IBRL 0.142／0.73，純 TD3 0.191／0.77，E1 0.341／0.91，LQBC 0.355／0.93（唯一有明顯差距的 N）。
  - N = 50（老師 0.059）：IBRL 0.715／0.96，E1 0.652／0.98，LQBC 0.756／0.98，差距消失，E1 略低。
  - 讀法：從「學不起來」到「全都學得起來」的轉折很陡，在 20 到 50 條之間；我們的方法只在 N = 25 附近明顯贏。等 seed 1、2 確認。
- 2026-12-16 08:20 **全部完成**（48 個 run）。結果：`results/EXP_B7/summary.md`。N = 25（3 seeds）：IBRL soft AUC 0.047 ± 0.082（seed 1、2 為 0），E1 0.305 ± 0.032，LQBC 0.378 ± 0.025，純 TD3 0.313 ± 0.107。H1 ✅、H2 ✅；但老師 ≥ 0.05 的條件不成立，且我們的方法和純 TD3 沒有差別（不被爛老師拖累，而不是學到更多）。

## EXP_B7-2 (2026-12-16 08:38, rows 199–241)

User 08:40: plain TD3 for setting 2 (N = 20) and setting 5 (N = 25, exp5 learner), seeds 0–2, as cut-in jobs (1M).
Then normal runs extend to 2M: settings 2 and 5 (IBRL, E1, LQBC first, then their TD3), then setting 3 (N = 25, all 4 arms).

- Extension: copy the 1M run to `runs/tmp2/EXP_B7/2m/d<N>/<arm>-s<seed>` (hard-linked ckpt, metrics cut at the ckpt step),
  `--resume` from its last checkpoint (908.8K: the last episode end before 1M) to 2M, W&B group `EXP_B7_2M`.
- Replay and label buffers grow to 2M rows. With the default 1M FIFO the demos (first rows) would be overwritten after
  ~1M steps in every arm; TD3 would lose its only demo information while the teacher arms keep the teacher.
- Row 199: resume smoke test (d25_x5 LQBC s0 → 935K, `runs/tmp2/EXP_B7/2m_smoke/`): OK 08:39 (replay 936,131 rows, no wrap).
