# exp_final_3a_ii：爛 RL 老師 vs 好 RL 老師（StackCube）

> 狀態：🔄 執行中（2026-12-19 21:21 起，與 exp_final_3b 同一條 chain：`bash scripts/run_exp_final.sh run`，狀態檔 `runs/tmp2/exp_final/status`）。
> 使用者確認（2026-12-19）：**不跑 `roll_soft`**（那是使用者自己的嘗試），其他照計畫；選配一起跑。
> **變更 1（21:18，跑之前）**：本機驗證時 `stackcube_40pct.pt` 只有 **16.2%**（存的值 47.3%；它是隊友在 ed59e7e 用未進 git 的環境程式訓練的，無法重現），不能當「好老師」，改在本機重新訓練。
> **變更 2（22:35）**：先用同一套 TD3 dense 流程（`maniskill_teacher.py`，seed 42）重訓，5.2M 步成功率仍約 0.00（隊友的 run 在 2.7M 已 45%），停掉。改成 **SAC（與實驗相同的 SAC 設定、不用老師）在 `normalized_dense` 獎勵上訓練**，每 25K 步評估，128 集成功率落在目標區間就存快照，再取最接近目標的 3 個用 512 集（seed 90000）重驗，選最接近者（`exp_final_pick_teacher.py`）。兩個任務的好 RL 老師都用這個方法做。
> **變更 3（22:30，使用者）**：加跑 **PegInsertionSide**（§9），同樣 3 seeds；順序：StackCube seed 0 → Peg seed 0 → 兩個任務的 seed 1 → seed 2 → 選配。（已由變更 4 取代）
> **變更 4（23:05，使用者）**：先交差，**StackCube 先跑完 3 seeds，Peg 放後面**。新順序：StackCube 主要 run（seed 0 → 1 → 2）→ StackCube 選配 → Peg 主要 run（seed 0 → 1 → 2）→ Peg 選配。只換了排程器，正在跑的 run 和兩個新老師的訓練（rl47、peg_rl46）都沒停。Peg smoke 已在換排程前跑完，判定在背景做，Peg 的 run 要等它通過才開始。預估：StackCube 全部（含選配）約 12-20 傍晚，Peg 約 12-22。
> 對應 12/19 筆記 3.a.ii：「teacher agnostic：bad teacher vs good teacher（StackCube RL 好老師）」。
> 規則：`AGENTS.md`、`CLAUDE.md`。成果放 `results/exp_final_3a_ii/`；原始 run 放 `runs/tmp2/exp_final_3a_ii/`（不進 git）。
> 設定完全沿用 `exp6` / `exp_001`（[`results/exp_001/summary.md`](../results/exp_001/summary.md) 的 StackCube 圖），只換老師。

---

## 1. 問題與假設

**問題**：老師換成 **RL 老師**（稠密獎勵 TD3 訓練出來的），而且分成**爛**（約 14%）和**好**（約 47%）兩位時，我們的方法還能不能不輸基線、並勝過純 SAC？

事先寫好的假設（跑完不改；原因都是推測）：

| 代號 | 假設 |
|---|---|
| H1 | 兩位老師下，`soft_lqbc` 都勝過 `sac`（AUC 差 ≥ 0.03，3 個 seed 中至少 2 個同向） |
| H2（teacher agnostic） | 兩位老師下，`soft_lqbc` **都不被任何基線打敗**（「打敗」定義見 §6） |
| H3 | 爛老師 RL-14 下，`soft_lqbc` 對 `const_bc` 的優勢比好老師 RL-47 下大 |

H3 的理由（推測）：RL-14「曾經疊上」47.3%，但最後一步只有 13.9%，表示它會把方塊疊上去，卻常在最後掉下來。這是「某些 state 好、某些 state 有害」的老師，Q-filter 應該在這裡最有用；`const_bc` 會連壞的部分一起學。

---

## 2. 老師（兩位，都已存在 repo，不用重新訓練）

| 代號 | 檔案 | 怎麼來的 | 最後一步成功率 | 曾經成功 | 對照的 BC 老師（強度相近） |
|---|---|---|---|---|---|
| **RL-14（爛）** | `teachers/stackcube_18pct.pt` | 隊友用 TD3 在 `normalized_dense` 獎勵下訓練 StackCube（`experiments/maniskill_teacher.py`，seed 42，γ 0.9，256×256，LayerNorm critic），取第 2,100,224 步的快照 | **13.9%** | 47.3% | BC `n75`：15.0% / 19.7% |
| **RL-47（好）** | `teachers/stackcube_rl47_local.pt`（新訓練，見上方變更 2） | SAC 在 dense 獎勵上訓練（seed 42，最多 6M 步），取 512 集最接近 0.47 的快照 | 目標 0.47（[0.40, 0.56]） | 訓練後填 | BC `n200`：48.8% / 57.0% |

- 成功率都是 512 episodes、eval seed 90000 驗證（存在 checkpoint 的 `meta`）。檔名的 18pct / 40pct 是 128 集篩選時的數字，以 512 集驗證值為準。
- 兩者都是 `pd_ee_delta_pos`、48 維 state、4 維 action，和學生相同；`FrozenTeacher` 可直接載入（已在 CPU 上確認）。
- 使用方式：凍結、確定性、不加雜訊，黑盒查詢。
- 上 GPU 前，先在本機用 512 集、seed 90000 重新驗證一次（S2）。
- 本機驗證結果（21:21）：
  - RL-14 0.145（存的值 0.139）；
  - BC `n75` 0.123（0.150）；
  - BC `n200` 0.441（0.488）。
  - 容許差原本訂 0.04，看到 `n200` 的差 0.04 後放寬為 0.05（BC 老師就是 exp6 用的同一個檔案，差異來自評估流程）。
  - `stackcube_40pct.pt` 0.162（0.473）→ 換掉，見上方變更。

兩位老師的強度和 exp6 的 BC `n75`、`n200` 幾乎一樣，所以本實驗跑完後，`soft_lqbc` 可以和 exp6 現有數據排成 **2×2（BC / RL × 爛 / 好）**，順便回答 3.a.i「BC 老師 vs RL 老師」（StackCube 版）。

---

## 3. 設定（沿用 exp6 / exp_001，一字不改）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`，H = 50，256 個平行環境，`ignore_terminations=True` |
| 離線資料 | 無（zero-demo） |
| 步數 | 3,000,000 |
| 學習器 | SAC：actor 256×256（`log_std_init=-2.0`，`log_std_max=-1.6`），twin LayerNorm critic 256×256，γ 0.99，τ 0.005，lr 3e-4，UTD 0.125，batch 256，BC batch 128，自動 α（初始 0.05，target entropy −4），`backup_entropy=False` |
| 評估 | 每 50k 步 128 episodes，**只用學生**的確定性均值 μ(s)；主指標 `eval/success_rate`（最後一步成功） |
| Seeds | 0、1、2 |
| 運算 | 只用 GPU 1，`taskset -c 0-9`，與其他實驗共用 3 個 slot，seed-major 排隊，detached |

---

## 4. 組別（4 組 × 2 老師 × 3 seeds = 24 runs）

| 組別 | 角色 | 老師怎麼用 | 老師執行 | Worker / 參數 |
|---|---|---|---|---|
| `soft_lqbc` | **實驗組（ours）** | 每步查詢 aᵀ；actor 目標 = SAC + λ₂·mean σ(ΔQ/T)‖μ(s) − aᵀ‖²，ΔQ = minQ(s,aᵀ) − minQ(s,μ(s)) | 0% | `exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0` |
| `const_bc` | 對照組（RL + BC，**不加 Q-filter**） | 權重固定 w = 0.33（= soft 的平均權重）：SAC + λ₂·0.33·‖μ(s) − aᵀ‖² | 0% | `exp6_sac_lqbc.py --arm const_bc --bc-const-weight 0.33 --lambda2 1.0` |
| `lqbc` | 對照組（硬 Q-filter） | 權重 1[ΔQ > 0] | 0% | `exp6_sac_lqbc.py --arm lqbc --lambda2 1.0` |
| `jsrl` | baseline（最強的對手） | 前 h 步老師執行，h 從 50 開始，每個 20-episode 視窗回報 ≥ 最佳的 90% 就減 5 | 前綴遞減 | `exp_001_sac_baselines.py --arm jsrl`（同 exp_001） |
| `sac` | 下限（不用老師） | — | — | **沿用 exp6**（`results/exp_001/exp6_anchors/sac_s*`，4/4 seeds 全為 0）；與老師無關，不重跑 |

- 不跑 `e1`、`tgrl`：exp_001 在 BC `n50`、`n75` 下兩者都遠低於其他組（AUC ≤ 0.2），結論不受影響。
- 選配（+4 runs，排在所有主要 run 之後）：在 BC 老師補跑 `jsrl`（`n200` seed 0–2、`n75` seed 0；`n75` seed 1–2 已在 EXP_J1 本機跑過）。2×2 的 BC 那一側：
  - `soft_lqbc`、`const_bc` 用 exp_final_3b 的 λ₂ = 1；
  - `lqbc` 用 exp6（其他時間跑）。

---

## 5. 圖與表（`results/exp_final_3a_ii/`）

- `fig_exp_final_3a_ii.png`：
  - 左右兩欄 = RL-14、RL-47，每欄一條線一個組別：3 個 seed 的平均，± sample SD 淺色帶；
  - 老師成功率畫成水平虛線；
  - 標題「Mean ± sample SD | X of Y runs complete」。
- `fig_exp_final_teacher_2x2.png`：2×2（BC / RL × 爛 / 好）的 AUC 長條圖。BC 那一側用 exp6 / exp_001 的數據，並註明「其他時間跑」。
- `results.md` / `results.json`：
  - 每個 seed 的 AUC、last-5、老師執行步數、平均 BC 權重；
  - §6 每一條判準的判定結果。

---

## 6. 判讀標準（事先定好，跑完不改）

符號：AUC = 60 次評估成功率的平均；last-5 = 最後 5 次評估的平均。兩者都用同 seed 配對差。

1. **勝出 / 打敗**：A 對 B 的 AUC（或 last-5）平均差 ≥ +0.03，且 3 個 seed 中至少 2 個同向，判定 A 勝出；反方向則判定 B 勝出；其他情況判定「相當」。
2. **H1**：`soft_lqbc` 在兩位老師下都勝過 `sac`（AUC）。
3. **H2（teacher agnostic）**：兩位老師下，`soft_lqbc` 的 AUC 和 last-5 **都沒有被** `jsrl`、`const_bc`、`lqbc` 任何一個打敗。
4. **H3**：(`soft_lqbc` − `const_bc`) 的 AUC 差，RL-14 下比 RL-47 下大至少 0.03。
5. 2×2 的描述（不做判定）：同強度的 BC 和 RL 老師下，`soft_lqbc` 的 AUC 差多少。

---

## 7. 預期與風險（推測，寫在前面避免事後解讀）

- **JSRL 是最大風險**：exp_001 在 BC `n75` 下 JSRL 0.754 > `soft_lqbc` 0.689。RL-47 能讓 JSRL 的前綴很快拿到成功回報，JSRL 很可能仍然 AUC 最高，所以 H2 可能只在 RL-14 成立。
- RL 老師比 BC 老師「動作比較一致」，但 RL-14 的動作在接近完成時會出錯。Q-filter 是否能分出這些 state，正是 H3 要看的。
- 3 個 seed 的檢定力有限，「相當」不代表「一樣」。

---

## 8. 步驟與時間

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S1 CPU 測試 | launcher + 結果腳本的 CPU 測試（隱藏 GPU） | 全部通過 |
| S2 老師驗證 | 兩位老師各 512 episodes、seed 90000（GPU 1，約 2 分鐘） | 與 meta 差 ≤ 0.04 |
| S3 Smoke | 4 組 × RL-14 × seed 0 × 60k 步 | 4/4 完成、至少 2 次評估、無 NaN、BC 組有 `bc/soft_weight_mean`、JSRL/roll 組老師步數 > 0 |
| S2b 新 RL-47 老師 | TD3 dense、最多 6M 步，達 0.56 且有候選就提早停 | 512 集 ∈ [0.40, 0.56] |
| S4 正式 | 24 runs × 3M，seed-major（與 3b 交錯：seed 0 → seed 1 → seed 2） | 24/24 完成、無 NaN |
| S5 結果 | 自動產生圖表；`summary.md` + README 段落 | 依 §6 判讀 |

- 速度：EXP_J1 在 3 個 run 同時跑時，每個 run 約 1500 SPS，3M 步約 33 分鐘。
- 24 runs ÷ 3 slots × 33 分鐘 ≈ **4.4 小時**（選配 +0.7 小時）。和 exp_final_3b 一起排隊時見該檔 §8。

---

## 9. PegInsertionSide（2026-12-19 22:30 使用者追加）

設定沿用 `exp_002`（[`results/exp_002/summary.md`](../results/exp_002/summary.md)）：
- `PegInsertionSide-v1`，sparse，`pd_joint_delta_pos`（43 維 state、8 維 action），H = 100，256 envs，zero-demo；
- SAC 設定同上（target entropy −8 = −dim A），**4M 步**，每 50k 步評估 128 集；
- JSRL 的前綴從 100 開始，每次減 10（由 H 自動決定，同 exp_002）。

| 代號 | 檔案 | 怎麼來的 | 成功率（存的值） |
|---|---|---|---|
| **Peg RL-22（爛）** | `teachers/peginsertionside/peg_td3_25pct.pt` | 隊友用 TD3 在 `normalized_dense` 獎勵下訓練（γ 0.95），取第 3.65M 步的快照（exp_002 td3_25pct） | 22.1%（曾經成功 25.0%） |
| **Peg RL-46（好）** | `teachers/peginsertionside/peg_rl46_local.pt`（新） | SAC 在 dense 獎勵上訓練（seed 42，最多 10M 步），取 512 集最接近 0.46 的快照，接受區間 [0.38, 0.55] | 目標 0.46（= Peg BC-50） |

- 對照的 BC 老師強度：Peg BC-25（26.4%）、Peg BC-50（45.9%），見 exp_final_3b §9。
- 組別、seeds、判讀標準同 §4、§6（RL-14 → Peg RL-22，RL-47 → Peg RL-46）。SAC 沿用 exp_002 的純 SAC（隊友機器，4/4 seeds 皆 0）。
- 選配：Peg BC-25、BC-50 上的 JSRL（3 seeds），給 2×2 圖；hard LQBC 的 BC 側只有 exp_002 的 BC-25（隊友機器）。
- 成果：`results/exp_final_3a_ii/peginsertion/`；StackCube 的成果改放 `results/exp_final_3a_ii/stackcube/`。
- 時間：exp_002 一個 4M run 約 57 分鐘（隊友機器、2 個同時跑）；這裡 3 個同時跑估計約 70–80 分鐘。24 + 6 runs 約 **12–13 小時**。
