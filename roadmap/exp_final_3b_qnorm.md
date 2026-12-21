# exp_final_3b_qnorm：為什麼固定權重 BC 不會被弱老師壓住？（Q 正規化對照 + λ 加大）

> 狀態：🔄 執行中（2026-12-20 23:50 起，插隊：`bash scripts/run_exp_final_qnorm.sh run`，狀態檔 `runs/tmp2/exp_final_3b_qnorm/status`）。使用者 2026-12-20 23:45：「寫 Q 正規化 roadmap 和程式跑 smoke，然後插隊跑那 12 個 run」。
> 背景：團隊 12-20 討論後考慮把主方法改成「RL + 固定權重 BC（即時查詢老師）」。這個實驗補新故事最缺的機制：λ₂ 大到 10，學生還是遠遠超過老師，原因是什麼。
> 規則：`AGENTS.md`、`CLAUDE.md`。成果放 `results/exp_final_3b/stackcube/qnorm/`；原始 run 放 `runs/tmp2/exp_final_3b_qnorm/`（不進 git）。
> 設定完全沿用 `exp_final_3b`（[`roadmap/exp_final_3b.md`](exp_final_3b.md) §3），只改 actor loss 的正規化和 λ₂。

---

## 1. 問題與假設

**觀察（exp_final_3b，StackCube，弱 BC 老師 `n75`，本機 0.123）**：
- `const_bc`（權重固定 0.33）在 λ₂ = 1、3、10 時，AUC 0.67–0.72，last-5 約 0.9，遠超老師。
- 最佳 λ₂ 在兩位老師下都是 10，λ₂ 0.1–0.3 反而不穩。

**現有 log 裡的線索**（`train/q_mean`，seed 0）：

| n75，const_bc | 訓練初期 | 約 0.75M | 約 1.5M | 3M |
|---|---|---|---|---|
| λ₂ = 10 | −0.2 | 10 | 77 | 84 |
| λ₂ = 1 | −0.2 | 50 | 79 | 92 |
| λ₂ = 0.1（沒學好） | −0.2 | 3 | 11 | 3 |

我們的 actor loss 是 `(α·logπ − Q).mean() + λ₂ · w · ‖μ − a_T‖²`，Q 沒有正規化。Q 從 0 長到 80–90，所以 RL 項的梯度也跟著放大，BC 項的相對比重自己縮小約 100 倍（**隱性退火**，推測）。TD3+BC 之類的方法會把 RL 項除以 mean|Q|，BC 的比重就固定不變。

**假設**（跑完不改；原因都是推測）：

| 代號 | 假設 | 判定 |
|---|---|---|
| Q1（正規化後會被老師壓住） | `const_bc + Q 正規化` 在 λ₂ = 10 時，AUC 和 last-5 都比原本的 `const_bc` λ₂ = 10 低 ≥ 0.10 | 3 seeds 平均差 ≥ 0.10，且 ≥ 2/3 seeds 同方向 |
| Q2（λ 越大，正規化傷得越多） | (原本 − 正規化) 的 last-5 差，λ₂ = 10 比 λ₂ = 1 大 | 描述性 |
| Q3（不正規化時 λ 很寬） | 原本的 `const_bc` 在 λ₂ = 30 的 AUC 和 λ₂ = 10 差不到 0.05；λ₂ = 100 才開始掉 | 描述性；畫出 λ₂ 0.1–100 的完整曲線 |
| Q4（機制） | 原本的 `const_bc` 中，BC 項梯度 / RL 項梯度 的比例隨 Q 長大而下降；正規化之後不降 | 用 `train/q_mean`、`bc/bc_loss`、`bc/rl_loss` 描述 |

**怎麼解讀**：
- Q1 成立：固定權重 BC 不會被弱老師壓住，靠的是 Q 長大造成的隱性退火。以前的方法把 Q 正規化，這個好處就不見了，這可能是「BC 約束會被老師限制」這個結論的來源（推測，要寫成「在 Q 正規化的設定下」）。
- Q1 不成立（正規化後一樣好）：隱性退火不是主因。那可能是即時查詢老師（標籤都在學生自己的 state 上）本身就讓 BC 不傷人，需要 D 實驗（固定 demo vs 即時查詢）來分。兩種結果都能寫進論文。

---

## 2. 組別

都是 StackCube、BC 老師 `n75`（`teachers/exp5_demo_count/stackcube_n75.pt`，本機 512 集 0.123）、seeds 0、1、2。

| 代號 | 組別 | actor loss | λ₂ | run 數 |
|---|---|---|---|---|
| A | `const_bc` + Q 正規化 | `(α·logπ − Q).mean() / max(mean|Q(s, a_π)|, 1) + λ₂ · 0.33 · ‖μ − a_T‖²` | 1、10 | 6 |
| C | `const_bc`（原本） | `(α·logπ − Q).mean() + λ₂ · 0.33 · ‖μ − a_T‖²` | 30、100 | 6 |

- 正規化的分母 detach，所以只改 RL 項的大小，不改它的方向。下限 1：訓練初期 |Q| < 1 時和原本完全一樣，差別只在 Q 長大之後。
- 只除 RL 項（含熵項），BC 項不動；α 的自動調整不變。
- 對照（不重跑）：`exp_final_3b` 的 `const_bc` n75 λ₂ 0.1、0.3、1、3、10 和 `soft_lqbc` 同一網格。

---

## 3. 設定

和 `exp_final_3b` 一字不改：`StackCube-v1`、sparse 獎勵、`pd_ee_delta_pos`、H = 50、256 個平行環境、zero demo、SAC（twin LayerNorm critic、auto-α、UTD 0.125、batch 256、BC batch 128）、3M 步、每 50K 步評估 128 集、老師凍結、只查詢不執行、即時標籤 buffer。

程式：`experiments/exp6_sac_lqbc.py` 新增 `--q-normalize`、`--q-norm-floor`（預設關，關的時候和原本完全一樣；兩條 actor 更新路徑都改：一般路徑和 CUDA graph）。單元測試：`experiments/test_exp6_sac_lqbc.py` 的兩個 `test_q_normalize_*`（17 passed）。

---

## 4. 排程（GPU 1，插隊）

- 全部是插隊實驗：用 `runs/tmp2/PRIORITY_WAITING` 旗標，拿下一個空出來的 GPU 1 位子，不停任何正在跑的 run；12 個 run 都開始後放下旗標，exp_final 的 Peg 佇列接著跑。
- smoke：`qnorm:10:0`、`plain:100:0` 各 60K 步，同一個位子依序跑。判定：跑完、≥ 2 次評估、數值都有限、`q_normalize` 和 λ₂ 寫對、有 BC 權重、老師執行 0。通過才開正式 run，失敗就停。
- 正式 run 順序（seed-major）：seed 0 的 qnorm λ1 → qnorm λ10 → plain λ30 → plain λ100，再 seed 1，再 seed 2。
- 時間：StackCube 3M 約 45 分鐘一個。Peg 的 3 個 run 在 23:36–23:44 才開始，第一個空位約 00:50；預計 12-21 凌晨 4–5 點全部完成。Peg 佇列延後約 3–4 小時。

---

## 5. 成果

- `results/exp_final_3b/stackcube/qnorm/`：`fig_exp_final_3b_qnorm.png`（上排：λ₂ 0.1–100 的 AUC 和 last-5，原本 vs 正規化 vs soft；下排：學習曲線和 Q 值曲線）、`results.md`、`results.json`。
- 跑完寫 `summary.md`，並在 `results/README.md` 的 exp_final_3b 段落加一行。

---

## 6. 第二階段：soft LQBC + Q 正規化（使用者 12-21 加，9 個 run）

**問題。** 第一階段發現，不正規化時 BC 會因為 Q 長大而自己退場（隱性退火）。這可能就是 Q-filter 沒有優勢的原因：本來應該由 Q-filter 負責「學生超過老師的地方就關掉 BC」，但隱性退火已經替它做完了。拿掉隱性退火（Q 正規化）以後，Q-filter 會不會勝過 RL + 固定 BC？

**第一階段跑完後才寫的預測（推測）：不會。**
- Q 正規化只除 actor 的 RL 項。Q-filter 的權重 σ(ΔQ/0.3) 用的是 critic 原始的 Q，所以權重不變。
- 前期 Q ≈ 0，ΔQ ≈ 0，所以 σ ≈ 0.5，比 const 的 0.33 大。前期 BC 反而更強，λ₂ 10 應該一樣卡住。
- soft 在 n75 上最後的權重仍有 0.23–0.30，沒有真正關掉 BC。shuffle ≈ soft。

**假設（判定寫在 `exp_final_qnorm_results.py` 裡）：**
- **Q5（主要）**：Q 正規化下，soft LQBC 在 λ₂ 1 或 10 的 AUC 比 RL+BC + Q 正規化高 ≥ 0.05（配對差的平均，≥ 2/3 seeds 同方向）。
  - 成立：Q-filter 在沒有隱性退火時有用。論文可以寫「Q-filter = 明確退火，取代 Q 尺度的隱性退火」。
  - 不成立：Q-filter 在兩種設定下都不比固定 BC 好，轉向 RL + 固定 BC 的論證更完整。
- **Q6（描述）**：soft + Q 正規化 λ₂ 10 的 last-5 < 0.5（也卡住）。
- **Q7（描述）**：各組最好的 λ₂ 的 AUC。λ₂ 3 用來看 soft + Q 正規化的懸崖在哪（const + Q 正規化沒有 λ₂ 3，只做描述）。

**組別。** `soft_lqbc` + `--q-normalize --q-norm-floor 1.0`，溫度 0.3，λ₂ 1、3、10，seed 0–2。其他設定和第一階段一樣。輸出目錄：`runs/tmp2/exp_final_3b_qnorm/n75/soft_lqbc_qnorm-l{λ}-s{s}`。

**排程。**
- 指令：`QN_PHASE=2 bash scripts/run_exp_final_qnorm.sh run`，插隊。
- smoke：`softqn:10:0` 60K 步。另外檢查 arm 是 soft_lqbc、`q_normalize` 為真。
- 正式 run（seed-major）：λ₂ 1 → 3 → 10，seed 0、1、2。
- 狀態檔：`status2`。狀態頁第 606–615 列。
- 3M 約 45 分鐘一個，9 個 run 約 3 小時，Peg 佇列再延後約 3 小時。

**成果。** 同一個結果資料夾。圖和 results.md 會多出 soft + Q 正規化這組，以及 Q5–Q7 的判定。
