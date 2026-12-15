# EXP_B5 很爛的老師（約 0.1，50 條 demo）下的 7 種方法 ＋ Explore（我們的新方法）：StackCube

2026-12-15 初版。狀態：🔄 程式寫好、CPU 測試通過（13/13），2026-12-15 14:33 開跑（`scripts/run_exp_b5.sh queue`）。

同時：EXP_B4 的排程依使用者要求暫停（14:18）。正在跑的 D、E、G seed 0 會跑完，其餘 14 個正式 run 暫停。EXP_B3 從 10:34 起暫停。

## 0. 為什麼做 B5（EXP_B4 seed 0 學到的事）

- **所有組都擠在一起。** B4 的老師是 0.35、replay 有 100 條成功 demo，7 組學生在 300K 步左右都超過 0.8，最後都到 0.96–0.98。
- **用 Q 選誰執行，實際上等於擲硬幣。** ΔQ/Q_max 的中位數約 0.01，乘上 β = 10 後 sigmoid 約 0.5。85–95% 的狀態 p(老師) 落在 0.4–0.6，所以 A 和 C 幾乎是同一個實驗。
- **B2 和 B4 差很多，主要是網路寬度。** RL 寬度 2×1024 改成 2×256 後，學生 AUC 從 0.65 升到 0.82（B2 拆解）。老師從 0.62 降到 0.35、demo 從 200 條降到 100 條，影響都很小（0.82 → 0.79）。
- **老師變爛卻沒有傷害，可能是因為學生主要從 replay 裡的成功 demo 學。** 插隊實驗（第 67 列，B4 A 但 replay 不放 demo）正在檢查這件事。

## 1. 問題與假設

要解的問題：**老師幾乎沒用（約 0.1）、demo 只有 50 條時，哪種方法學生學得最好？讓學生在老師附近探索、但不完全照抄，有沒有幫助？**

- **H1：** 老師約 0.1 時，「一半時間執行老師」的組（A–E）會被老師拖慢，學生自己執行的組（F E1、G LQBC、J 無老師）會比較快。
- **H2（Explore）：** H Explore 比 A IBRL soft 快（學生 AUC 高至少 0.03，3 個 seed）。
- **H3（形狀，不只是噪音）：** H Explore 比 I 高斯對照快。如果 H ≈ I，表示有用的只是「多加噪音」，不是環狀加方向限制這個形狀。
- **H4（老師有沒有用）：** 和 J 無老師比較。若所有組都 ≈ J，表示這個設定下老師不重要。

## 2. 老師（B5-1）

- **不重新訓練。** 沿用 EXP_B4 50 條 demo flow 老師的最後一個 checkpoint（100K 步，EMA 權重）：`runs/tmp2/EXP_B4/teacher/flow/ckpt_s100000.pt`。
- **重新量過**（`runs/tmp2/EXP_B5/teacher/flow/`，範圍 [0.05, 0.15]）：
  - 一次取一個動作（step mode）：**0.094**（success_once 0.12），512 個 episode。
  - 一次跑完整個 chunk（TIGER 用）：0.018。
  - TIGER λ_env = 10（Eq. 5，R_fail = 3.0）。
- 老師檔案：`teachers/stackcube_flowbc_demos50_p09.pt`。
- **Replay 裡的 demo：** `stackcube_rl_demos50.pt`（50 條、2,409 步，全部成功）。

## 3. 組別：10 組 × 3 個 seed

共同設定和 EXP_B4 完全相同（沒寫在表裡的都一樣）：TD3 式 twin critic、n-step 3、γ 0.99、UTD 0.5、256 個環境、寬度 2×256、探索噪音 0.1、β = 10、1M 步、每 25K 評估 128 個 episode、最後 512 個 episode。

| 組 | arm | 誰執行 | TD target 在 s′ 用誰 | actor loss |
|---|---|---|---|---|
| A IBRL soft（對照） | `ibrl_soft` | Q soft | Q soft | −Q |
| B TIGER＋IBRL soft（無預訓練） | `tiger_soft` | Q soft ＋ M1、M2 | Q soft | −Q |
| C 隨機＋隨機 | `rand_rand` | 機率 0.5 老師 | 機率 0.5 老師 | −Q |
| D 隨機執行＋Q boot | `rand_qboot` | 機率 0.5 老師 | Q soft | −Q |
| E Q 執行＋隨機 boot | `q_randboot` | Q soft | 機率 0.5 老師 | −Q |
| F E1（ours，exp4） | `e1` | EMA 排程＋探測環境 | 只用學生 | −Q |
| G Live Q-filter BC | `lqbc` | 只有學生 | 只用學生 | −Q ＋ Q 過濾的 BC |
| **H Explore（ours，新）** | `explore` | Q soft；選到老師時執行 a_T ＋ δ（見 §4） | Q soft | −Q |
| I 高斯對照 | `gauss` | Q soft；選到老師時執行 a_T ＋ N(0, σ²I)，σ 使平均距離和 H 一樣 | Q soft | −Q |
| J 無老師 | `noteach` | 只有學生，從不問老師 | 只用學生 | −Q |

- H、I 和 A 只差一件事：選到老師的那一步，實際執行的動作。學習目標完全不變（off-policy TD3），所以不會讓最優解偏掉。
- I 是 H 的對照：證明有用的是「形狀」，不只是「多加噪音」。
- J 回答「老師到底有沒有用」：replay 裡一樣放 50 條 demo，只是從不問老師。

## 4. Explore 的定義

控制模式是 `pd_ee_delta_pos`：動作 = (dx, dy, dz, 夾爪)，已經是末端位移（task space），所以幾何距離直接在動作上算。這個控制模式沒有朝向這一維。

當 soft 規則選到老師時（其他時候和 A 一樣執行學生＋噪音 0.1）：

1. 抽一個方向均勻的 δ（xyz），長度 |δ| ~ U[r_min, r_max] = U[0.05, 0.2]。**不能和老師一模一樣（≥ r_min），也不能差太遠（≤ r_max）。**
2. 若老師的位移夠大（|a_T,xyz| ≥ 0.1），新的位移 a_T,xyz ＋ δ 和老師的方向夾角要 ≤ θ = 30°，不符合就重抽（最多 16 次）。都不符合時，改成沿著老師方向加長 r_min（夾角 0、距離 r_min）。
3. 老師位移很小（< 0.1，demo 裡一半以上的步驟都這樣）時不限制方向，只限制距離。
4. 夾爪照老師的（開或關是決策，不是幾何量）。
5. 最後截到 [−1, 1]。

- I 高斯對照：σ = 0.125 / (2√(2/π)) ≈ 0.078，使 E|δ| = 0.125，和 H 的平均距離一樣。
- 記錄：`explore/dist_mean`、`dist_q05`、`dist_q95`、`explore/sampled_frac`（抽樣成功、沒用到退回規則的比例）。
- 參數（r_min、r_max、θ、min_norm）可以從命令列改，這一版都用預設值。

**已知限制：**
- 老師大方向錯時，夾角限制會把學生綁在錯的方向附近。這一版先固定 θ；若 H < I，下一步試放寬 θ 或隨訓練退火。
- 已有相近做法：BCQ（Fujimoto 2019）在 BC 動作周圍加有界擾動；Residual RL（Silver 2018、Johannink 2019）學疊在老師動作上的修正量。Explore 的差別是擾動有下限（不准完全照抄），而且有方向限制。

## 5. 步驟與排程

1. **B5-1 老師確認**（約 2 分鐘）：✅ 0.094。
2. **B5-2 smoke**：只跑新的 H、I、J，seed 0、50K。通過條件：跑完、學生成功率都是有限數、Q 有限、J 的老師詢問數 = 0、H/I 有記錄 `explore/dist_mean`。A–G 已經在 B4 smoke 過，所以不重跑。
3. **B5-3 正式**：30 個 run，seed-major（10 組的 seed 0 → seed 1 → seed 2）。在 GPU 1 上和其他實驗共用 3 個位子；插隊實驗優先。預估約 8 小時。
- 檔案：`runs/tmp2/EXP_B5/{teacher,smoke,formal}/`，每個 run 有 `run.json`、`metrics.jsonl`、`ckpt.pt`（每 100K 存一次，可以用 `scripts/run_exp_b5.sh extend STEPS` 續跑）。W&B group `EXP_B5`。
- running 頁：第 68 列（老師）、69–71 列（smoke）、72–101 列（正式）。

## 6. 主要指標與判讀

- **主要指標：學生成功率**（只有學生，沒有探索噪音），曲線下面積 0–1M（AUC）、到 50%／80% 的步數、最後 512 個 episode 的成功率。
- 每組 3 個 seed，報 mean ± sample SD。差距小於 0.03 AUC 或在 SD 內，就判「沒有差別」。
- 診斷：`diag/p_*`（Q soft 的選擇機率分布）、`exec/teacher_frac`、`explore/*`。

## 7. 還沒決定的事（等使用者）

- β 要不要改（現在 p ≈ 0.5，Q 選擇沒有作用）。這一版維持 β = 10。
- Explore 的 θ 要不要隨訓練放寬。
