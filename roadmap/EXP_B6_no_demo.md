# EXP_B6 學生沒有 demo、只能查詢爛老師（25%、50%）：StackCube

2026-12-15 初版。狀態：🔄 程式寫好、CPU 測試通過（15/15），2026-12-15 16:57 開跑（`scripts/run_exp_b6.sh queue`）。

同時：EXP_B5 的排程依使用者要求暫停（16:49），讓位給 B6。seed 0 已經跑完 7 組（A–G），H Explore、I 高斯對照、J 無老師還沒跑。

## 0. 為什麼做 B6

- **replay 裡有 demo 時，老師幾乎不影響學生。**
  - B4（老師 0.35，100 條 demo）、B5（老師 0.09，50 條）、B5-2（MLP 老師 0.50 vs flow 0.62，200 條），學生 AUC 都在 0.70–0.84。
  - B5 seed 0 的 7 組只差 0.70–0.77：E1 0.768、E 0.757、D 0.721、A 0.716、B 0.710、C 0.710、LQBC 0.702。
  - 老師從 flow 換成 MLP（B5-2）沒有差別：0.828 vs 0.839 ± 0.015。
- **拿掉 demo，學生就學不起來。** B4 插隊（老師 0.35，replay 不放 demo），1M 步學生只有 0.03。
- **同學建議的設定**（學生只有一個可以查詢、但不完美的老師，例如 VLA；沒有任何 demo）正是老師會決定成敗的情況，也正是「後期拋棄老師」可以發揮的地方。
- **既有證據：** exp4 C5（沒有 demo、13.9% 的 RL 老師、γ 0.9、UTD 0.125、3M）裡，E1 比 IBRL soft 早到 0.9（1.75M vs 2.93M），最後老師執行比例 0.18 vs 0.43。

## 1. 情境與假設

**情境：** 學生手上只有一個可以查詢、但不完美的老師策略，沒有任何 demo，也看不到老師是怎麼訓練的。

**老師的來源：** 為了得到強度可以控制的老師，照 IBRL 的做法用 expert demo 訓練 BC 策略，再取訓練中成功率約 25% 和 50% 的快照當老師。這些 demo 只用來製造老師，學生和所有方法都接觸不到。

**補充比較：** 「demo 也放進學生 buffer」是 IBRL 論文的設定。這部分沿用 EXP_B4／B5／B5-2 的結果，放在補充部分，說明有 demo 和沒有 demo 時各方法的表現差在哪。

- **H1（老師有用）：** 有老師的組比 J 無老師學得快（學生 AUC 高至少 0.03，3 個 seed 中至少 2 個成立）。
- **H2（後期拋棄老師）：** F E1 的學生 AUC 和最後成功率不低於 A IBRL soft、K IBRL hard，而且老師執行和查詢的次數明顯較少。
- **H3：** 老師越爛（p25 對 p50），E1 相對 IBRL 的優勢越大。
- **H4（Explore）：** H Explore 不比 A IBRL soft 差。

## 2. 老師（B6-1）

- **一個 flow BC，用全部 200 條 demo**（`stackcube_rl_demos200.pt`）訓練 100K 步，每 1K 步存一個 EMA checkpoint，從同一次訓練取兩個快照：
  - **p25**：成功率在 [0.20, 0.30] 內、步數最多的 checkpoint。
  - **p50**：成功率在 [0.45, 0.55] 內、步數最多的 checkpoint。
- 挑選方式和 B4 相同：先用 128 個 episode 掃描，再用 512 個 episode 確認。確認的成功率也必須在範圍內（B5 時修正過的規則）。任一個老師挑不到，整條鏈就停下來回報。
- 用同一次訓練的快照，代表老師只差在訓練進度，不差在資料或結構。B5-2 已經顯示老師用 flow 還是 MLP 沒差，所以這裡沿用 flow。
- 檔案：`runs/tmp2/EXP_B6/teacher/{train,p25,p50}/`、`teachers/stackcube_flowbc_demos200_b6_pXX.pt`。

## 3. 老師混合量測（B6-2，`experiments/exp_b6_mix.py`）

目的：看 BC 老師被其他動作打斷後，還剩多少成功率。每個老師跑 256 個 episode，5 種混合方式：

| 方式 | 說明 |
|---|---|
| alone | 每步都是老師 |
| noise0.1 | 老師的動作加上 N(0, 0.1²)，等於 RL 的探索噪音 |
| step_rand25 | 每一步有 25% 機率改成隨機動作 |
| step_rand50 | 每一步有 50% 機率改成隨機動作，近似 p = 0.5 的選擇規則配上還沒學好的學生 |
| seg10_rand50 | 每 10 步一段，整段有 50% 機率是隨機動作 |

除了成功率，也記錄 success_once、「曾經抓到方塊 A」、「方塊 A 曾經疊到 B 上」，作為「爛但有東西學」的分階段證據。

只量測、不影響排程。如果 step_rand50 讓成功率幾乎歸零、seg10 卻保留下來，下一版就加「老師連續執行一整段」的組。

## 4. 學習器試驗（B6-3）

**問題：** 現在的學習器（B 系列）在沒有 demo 時，1M 步學不起來（B4 插隊只到 0.03）。所以先找一個沒有 demo 也學得起來的設定。

| | 學習器 B（B2–B5） | 學習器 C（接近 exp4 C5） |
|---|---|---|
| γ | 0.99 | 0.9 |
| n-step | 3 | 1 |
| UTD | 0.5（每 2 步更新一次） | 0.125（每 8 步更新一次） |
| 其他 | 寬度 2×256、lr 1e-4、探索噪音 0.1、β = 10、256 個環境 | 同左 |

- C 和 exp4 C5 還是有差別：C5 用 lr 3e-4、高斯 0.15 ＋ 20% 隨機動作、soft 溫度 0.2，這裡沒改，只改 γ、n-step、UTD。
- 試驗內容：老師 p50、seed 0、1M 步，{A IBRL soft、F E1} × {B、C}，共 4 個 run。
- **自動判斷：**
  - 兩組（A、F）學生 AUC 平均較高的學習器，用在正式 run。
  - 被選中的那一個設定的兩個試驗 run，就直接當正式的 p50 seed 0 run，不重跑。
  - 4 個 run 都沒有任何一個學到學生成功率 0.10：鏈停下來，回報使用者。

## 5. 正式（B6-4）：6 組 × 2 個老師 × 3 個 seed = 36 個 run

共同設定：學生的 replay 一開始是空的（`--no-demo-replay`），沒有預訓練，每 25K 步評估 128 個 episode，最後評估 512 個 episode，每 100K 存一個 checkpoint（可以用 `scripts/run_exp_b6.sh extend STEPS` 續跑），W&B group `EXP_B6`。

| 組 | arm | 誰執行 | TD target 在 s′ 用誰 | actor loss |
|---|---|---|---|---|
| J 無老師（下限） | `noteach` | 只有學生，從不問老師 | 學生 | −Q |
| A IBRL soft | `ibrl_soft` | P(T) = σ(β ΔQ / Q_max) | Q soft | −Q |
| K IBRL hard（新） | `ibrl_hard` | Q(s,a_T) > Q(s,a_L) 就用老師 | max(Q_T, Q_L) | −Q |
| G LQBC | `lqbc` | 只有學生 | 學生 | −Q ＋ Q 過濾的 BC |
| **F E1（ours）** | `e1` | EMA 排程＋探測環境 | 學生 | −Q |
| **H Explore（ours）** | `explore` | 同 A，但選到老師時執行 a_T＋δ | Q soft | −Q |

- 排程是 seed-major：seed 0 → 老師 p50 → p25 → 6 組，然後 seed 1、seed 2。
- 1M 步夠不夠還不知道（C5 用了 3M）。如果都還在上升，就用 extend 續跑。

## 6. 指標

- **主要：** 學生單獨的成功率（不加噪音）。
  - AUC：50K 到 1M 每次評估的平均。
  - 到 0.5、0.8 要幾步。
  - 最後 512 個 episode 的成功率。
- **老師用量：** 老師執行比例隨時間的變化（`exec/teacher_frac`）、總共執行和查詢老師幾次。
- **診斷：** p(老師) 的分布、Q 平均、E1 的 EMA。
- 每組 3 個 seed，報 mean ± sample SD。差距小於 0.03 或在 SD 內，就判「沒有差別」。

## 7. 風險

- 學習器 B、C 都學不起來 → 鏈停下來。下一步考慮 lr 3e-4、C5 的探索方式、2–3M 步，或老師連續執行一整段。
- BC 老師被每步混合打斷（第 3 節）→ 用 IBRL 一半一半選的組可能拿不到成功的資料。這本身就是 E1／Explore 能贏的地方，但也可能讓每一組都學不起來。
- 正式 36 個 run，每 3 個一起跑，約 12 小時。

## 8. Progress notes

- **2026-12-15 17:59: the chain stopped (rc 3).** p50 was found (10K steps, 0.535). p25 was not: the 1K-step grid jumped from 0.164 (3K) to 0.328 (4K).
  - Fix: one extra 6K-step training of the same flow BC with a checkpoint every 200 steps (`teacher/train_fine/`), used for p25 only.
  - The failed attempt is kept in `teacher/p25_grid1k/`.
- **19:52: p25 = 4.4K steps, 0.291** (512 episodes). Teacher files: `teachers/stackcube_flowbc_demos200_b6_p54.pt` (p50) and `..._p29.pt` (p25).
- **19:54: mixing test (256 episodes, success_at_end / ever grasped / ever on cube B):**

| teacher | alone | + noise 0.1 | 25% random steps | 50% random steps | 50% random 10-step segments |
|---|---|---|---|---|---|
| p50 | 0.57 / 0.90 / 0.79 | 0.20 / 0.83 / 0.62 | 0.00 / 0.65 / 0.31 | 0.00 / 0.42 / 0.07 | 0.04 / 0.73 / 0.46 |
| p25 | 0.30 / 0.74 / 0.58 | 0.15 / 0.67 / 0.45 | 0.00 / 0.53 / 0.19 | 0.00 / 0.33 / 0.03 | 0.04 / 0.59 / 0.30 |

  - The BC teachers collapse when other actions are mixed in step by step: 25% random steps already give 0 successes.
  - They are still "bad but useful": p25 succeeds 30% of the time, yet grasps 74% and gets the cube onto B 58% of the time.
  - Uniform random is the worst case. An early student acts near 0 plus noise 0.1, closer to the "+ noise 0.1" column.
