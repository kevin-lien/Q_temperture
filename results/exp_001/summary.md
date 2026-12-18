# exp_001：統一 SAC 骨幹下，Soft / Hard LQBC 對 E1、JSRL、TGRL（StackCube，n75 老師）

> 狀態：✅ 完成。n75：2026-12-18 05:32，新跑 12/12 runs；n50：2026-12-18 13:40，新跑 12/12 runs（見文末「n50 老師」一節）。皆 0 failed、無 NaN；`soft_lqbc`、`lqbc`、`sac` 沿用 exp6。計畫：[`roadmap/exp_001_sac_baselines.md`](../../roadmap/exp_001_sac_baselines.md)。
> 重畫：`bash scripts/run_exp_001.sh plot`（n75）；`EXP_001_TEACHER_TAG=n50 bash scripts/run_exp_001.sh plot`（n50，輸出到 `n50/`）

![exp_001](fig_exp_001.png)

## 問題

在和 `exp6` 完全相同的設定下（SAC 骨幹、零預載 demo、稀疏獎勵 `StackCube-v1`、弱黑盒 BC 老師 `n75` 15.0%），我們的方法（`soft_lqbc`、`lqbc`，老師只被查詢、不執行動作）能不能打平或勝過三個代表性的黑盒老師線上 RL 基線：讓老師執行動作的 `e1`、`jsrl`，以及同樣不讓老師執行、但用全域權重的 `tgrl`？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（48 維 state、4 維 action），$H=50$，`ignore_terminations=True` |
| 老師 | `teachers/exp5_demo_count/stackcube_n75.pt`（success_at_end 15.0%、success_once 19.7%），確定性黑盒查詢、不加雜訊 |
| 離線資料 | 無（zero-demo） |
| 步數 / 環境數 | 3,000,000 步 / 256 個平行環境 |
| Seeds | 4（`0, 1, 2, 3`） |
| 學習器 | SAC：Tanh-Gaussian actor（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm critic（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`policy_delay=1`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-4.0`）、`backup_entropy=False`。`e1`、`jsrl` 直接用 exp6 的 `SACLQBCAgent(arm="sac")`；`tgrl` 用 `TGRLAgent`，超參數相同 |
| 探索 | 學生動作 $a \sim \pi(\cdot \mid s)$（前 10k 步均勻隨機）；`e1`、`jsrl` 中被分配給老師的步數改由老師動作 $a^T = \pi^T(s)$ 執行 |
| 評估 | 每 50k 步評估 128 episodes，只用學生的確定性均值 $\mu_\pi(s)$，老師不參與；主指標 `eval/success_rate`（`success_at_end`） |
| 運算 | 3080 Ti server，只用 GPU 1，`taskset -c 0-9`，同時 2 個 run |

**指標定義**

| 符號 | 定義 |
|---|---|
| $\text{SR}_k$ | 第 $k$ 次評估的成功率（`success_at_end`），$k = 1, \dots, 60$，對應第 $50\text{k} \cdot k$ 步 |
| AUC | 曲線平均 $\frac{1}{60}\sum_{k=1}^{60} \text{SR}_k$（越大代表越早學會） |
| last-5 | 最終成功率 $\frac{1}{5}\sum_{k=56}^{60} \text{SR}_k$（2.8M–3.0M 步） |
| 成功啟動 | last-5 $\ge 0.5$ 的 seed 數 |
| $N^T$ | 老師執行總步數：環境中實際由老師動作 $a^T$ 推進的步數 |
| 老師查詢次數 | 呼叫老師 $\pi^T(s)$ 的總次數（計數方式見「限制」第 3 點） |

## 組別

| 組別 | 老師怎麼用 | 老師執行 | 來源 | 角色 |
|---|---|---|---|---|
| `soft_lqbc` | 每步查詢 $a^T$ 存入 label buffer；actor 目標 $= \text{SAC} + \lambda_2 \cdot \frac{1}{\lvert B \rvert}\sum_{s \in B} \sigma\!\left(\frac{\Delta Q(s)}{T}\right) \lVert \mu_\pi(s) - a^T \rVert_2^2$，其中 $\Delta Q(s) = \min_i Q_i(s, a^T) - \min_i Q_i(s, \mu_\pi(s))$、$T = 0.3$、$\lambda_2 = 1.0$、$\sigma$ 為 sigmoid | 0% | exp6 錨點 | 實驗組（ours） |
| `lqbc` | 同上，權重改為硬門檻 $\mathbf{1}[\Delta Q(s) > 0]$ | 0% | exp6 錨點 | 實驗組（ours） |
| `e1` | 每個 episode 以機率 $p_r$ 交給老師執行（每 5 個 episode 留 1 個給學生當 probe），$p_r = p_0 \cdot (1 - \text{EMA}_r)$，$p_0 = 0.6$，$\text{EMA}_r$ 為 probe episode 成功率的指數移動平均（$\alpha_{\text{EMA}} = 0.02$） | 自適應 | exp_001 | 對照組 |
| `jsrl` | 每個 episode 前 $h$ 步由老師執行、之後學生接手；$h$ 從 50 開始，每個 20-episode 視窗的平均回報不低於歷史最佳的 90% 時，$h$ 減 5，直到 0 | 前綴遞減 | exp_001 | 對照組 |
| `tgrl` | 主 actor 目標 $= \text{SAC} + \beta \cdot (\lVert \mu_\pi(s) - a^T \rVert_2^2 + Q^{\text{BC}})$，另有一個純 RL 的輔助 actor；全域權重 $\beta$（初始 1.0、步長 0.01、上限 2.0）：主 actor 的近期訓練回報高於輔助 actor 時 $\beta$ 加 0.01，否則減 0.01（兩者皆 0 時不動）；256 個環境由兩個 actor 各收 128 個 | 0% | exp_001 | 對照組 |
| `sac` | 不用老師 | 0% | exp6 錨點 | 下限 |

## 結果

| 組別 | 成功啟動 | AUC | last-5 | $N^T$ | 老師查詢 |
|---|---|---|---|---|---|
| `jsrl` | 4/4 | **0.754 ± 0.017** | **0.945 ± 0.015** | 0.33M | 0.33M |
| `soft_lqbc`（ours） | 4/4 | 0.689 ± 0.048 | 0.930 ± 0.016 | 0 | 3.00M |
| `lqbc`（ours） | 3/4 | 0.406 ± 0.286 | 0.682 ± 0.455 | 0 | 3.00M |
| `tgrl` | 2/4 | 0.195 ± 0.207 | 0.475 ± 0.546 | 0 | 191.37M |
| `e1` | 1/4 | 0.100 ± 0.192 | 0.246 ± 0.441 | 1.29M | 1.29M |
| `sac` | 0/4 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 0 |

所有數字為 mean ± sample SD，n = 4 seeds。

**各 seed**

| 組別 | AUC（s0, s1, s2, s3） | last-5（s0, s1, s2, s3） |
|---|---|---|
| `soft_lqbc` | 0.705, 0.687, 0.739, 0.625 | 0.945, 0.909, 0.939, 0.927 |
| `lqbc` | 0.679, 0.461, 0.004, 0.481 | 0.908, 0.891, 0.000, 0.930 |
| `jsrl` | 0.764, 0.765, 0.728, 0.757 | 0.967, 0.934, 0.938, 0.941 |
| `tgrl` | 0.030, 0.004, 0.401, 0.345 | 0.005, 0.000, 0.964, 0.930 |
| `e1` | 0.387, 0.010, 0.001, 0.000 | 0.906, 0.064, 0.013, 0.000 |

完整表格：[`results.md`](results.md)、[`results.json`](results.json)。

**曲線觀察**
- `jsrl` 起步最快：約 0.4M 步成功率已超過 0.4，`soft_lqbc` 約 0.7M 步才到同樣水準；約 1.2M 步之後兩條曲線幾乎重疊，最後都在 0.93–0.95。
- `jsrl` 的老師執行比例在約 0.65M 步降到 0，之後完全由學生自己收資料。
- `e1` 的老師執行比例一直維持在約 0.36–0.48：多數 seed 學不會，probe 成功率的 EMA 不上升，老師就一直執行。
- `tgrl` 和 `e1` 呈「全有或全無」：學會的 seed 最後超過 0.9，學不會的接近 0。

## 判讀

照計畫 §5 事先定好的標準：差值 $\ge 0.03$，且 4 個 seeds 中 $\ge 3$ 個同方向領先，才算勝出。

1. **對比執行類基線（`e1`、`jsrl`）**
   - vs `jsrl`：**不成立（`soft_lqbc` 沒有打平或勝過）**。AUC 差 $-0.065$，`jsrl` 在 3/4 seeds（s0、s1、s3）領先 → `jsrl` 勝出。last-5 差 $-0.015$（< 0.03）→ 平手。
   - vs `e1`：**成立（`soft_lqbc` 勝出）**。AUC 差 $+0.589$、last-5 差 $+0.684$，4/4 seeds 皆領先。
2. **對比全域自適應 BC 基線（`tgrl`）**
   - AUC：**成立（`soft_lqbc` 勝出）**，差 $+0.494$，4/4 seeds 領先。
   - last-5：**不成立（照規則不算勝出）**。差 $+0.455$，但只有 2/4 seeds 領先（`tgrl` 的 s2、s3 為 0.964、0.930，略高於 `soft_lqbc` 的 0.939、0.927）。
   - 成功啟動：`soft_lqbc` 4/4，`tgrl` 2/4。
3. **穩定性**：成功啟動 `soft_lqbc` 4/4、`jsrl` 4/4、`lqbc` 3/4、`tgrl` 2/4、`e1` 1/4、`sac` 0/4。SD 最小的是 `jsrl`（AUC 0.017、last-5 0.015）和 `soft_lqbc`（0.048、0.016）。

## 結論

- 在 n75（15%）老師下，**JSRL 是最強的基線**：起步比 `soft_lqbc` 快（AUC 高 0.065），最終成功率打平，4 個 seeds 都學會，而且只執行／查詢老師 0.33M 次。
- `soft_lqbc` 明顯勝過 `e1`，AUC 也明顯勝過 `tgrl`，穩定性和 `jsrl` 同為 4/4。
- 從「老師用量」看，`soft_lqbc` 每一步都查詢老師（3.00M 次），是 `jsrl` 的約 9 倍。如果要主打「老師很貴、查詢預算有限」，目前的 `soft_lqbc` 在這個設定下沒有優勢；它目前能主張的是「老師完全不需要在環境中執行動作」。
- 原本推測「老師越弱，JSRL 的優勢越小」，n50 的結果**否定了這個推測**：老師換成 6.6% 時，`jsrl` 和 `soft_lqbc` 的 AUC 差距從 0.065 擴大到 0.340（見下節）。

## 限制

1. 只有 4 seeds、單一任務、單一老師（n75），結論不能直接推廣到其他老師強度。
2. `soft_lqbc`、`lqbc`、`sac` 沿用 exp6 錨點，是在另一台機器（另一張 GPU）上跑的；`exp6_sac_lqbc.py` 在那批 run 之後才 commit（`7c0065b`），記錄的超參數一致，但無法完全確認是同一份程式碼。ManiSkill GPU 模擬不保證逐位元重現，所以「各 seed 領先數」把不同機器上同編號的 seed 配在一起比，只是照計畫規則計算，並不是真正的配對比較。
3. 老師查詢次數的計數方式不一致：`soft_lqbc`、`lqbc` 是每個環境步查一次；`e1`、`jsrl` 只在老師執行時計；`tgrl` 的 191M 推測是每次梯度更新對 replay batch 呼叫老師的累計（約 0.125 次更新 × 256 × 2 ≈ 64 次／環境步），不能和其他組直接比。
4. 3M 步時 `soft_lqbc` 和 `jsrl` 都已接近 0.93–0.95，last-5 有天花板效應，差異主要反映在 AUC。

原始資料：`runs/tmp2/exp_001/main/<arm>_n75_s<seed>/`（3080 Ti server，`~/Q_dev`）；錨點：`results/exp_001/exp6_anchors/`。

## n50 老師（6.6%）

> 2026-12-18 08:42–13:40，`EXP_001_TEACHER_TAG=n50`，其餘設定同上。原始資料：`runs/tmp2/exp_001_n50/main/`；圖表：[`n50/results.md`](n50/results.md)。
> repo 裡沒有 exp6 n50 的 `soft_lqbc`、`lqbc` 曲線，這兩組的數字取自 [`../exp6/results.json`](../exp6/results.json)，圖上沒有這兩條線。

![exp_001 n50](n50/fig_exp_001.png)

| 組別 | 成功啟動 | AUC | last-5 | $N^T$ | 老師查詢 |
|---|---|---|---|---|---|
| `jsrl` | 4/4 | **0.664 ± 0.069** | **0.915 ± 0.018** | 0.39M | 0.39M |
| `soft_lqbc`（ours） | 3/4 | 0.324 ± 0.220 | 0.687 ± 0.425 | 0 | 每步查詢（約 3.00M） |
| `lqbc`（ours） | 0/4 | 0.004 ± 0.003 | 0.011 ± 0.018 | 0 | 每步查詢（約 3.00M） |
| `tgrl` | 0/4 | 0.018 ± 0.004 | 0.020 ± 0.028 | 0 | 191.37M |
| `e1` | 0/4 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.44M | 1.44M |
| `sac` | 0/4 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 0 |

| 組別 | AUC（s0, s1, s2, s3） | last-5（s0, s1, s2, s3） |
|---|---|---|
| `soft_lqbc` | 0.020, 0.548, 0.361, 0.366 | 0.052, 0.866, 0.930, 0.902 |
| `jsrl` | 0.711, 0.617, 0.735, 0.595 | 0.927, 0.933, 0.909, 0.892 |
| `tgrl` | 0.021, 0.018, 0.013, 0.020 | 0.006, 0.062, 0.002, 0.011 |
| `e1` | 0, 0, 0, 0 | 0, 0, 0, 0 |

**判讀（同一套標準）**
1. vs `jsrl`：AUC **`jsrl` 勝出**（差 $-0.340$，4/4 seeds `jsrl` 較高）。last-5 平均差 $-0.228$，但只有 2/4 seeds `jsrl` 較高（`soft_lqbc` 的 s2、s3 較高，差距主要來自 `soft_lqbc` s0 沒學會）→ 照規則不算任一方勝出。
2. vs `e1`：`soft_lqbc` 勝出（AUC、last-5 皆 4/4 seeds 較高）。
3. vs `tgrl`：`soft_lqbc` 勝出（AUC 差 $+0.306$，3/4 seeds；last-5 差 $+0.667$，4/4 seeds）。
4. 穩定性：`jsrl` 4/4、`soft_lqbc` 3/4，其餘 0/4。

**觀察**
- 老師從 15% 降到 6.6%，`jsrl` 只小幅變慢（AUC 0.754 → 0.664，last-5 0.945 → 0.915），老師前綴到約 0.85M 步才縮到 0（n75 約 0.65M），老師步數 0.33M → 0.39M。
- `soft_lqbc` 退步較多（AUC 0.689 → 0.324），而且有一個 seed 沒學會。`e1`、`tgrl` 完全學不會。
- `e1` 的老師執行比例整段固定在約 0.48：學生的 probe 成功率一直是 0，EMA 不上升，老師就一直執行。

**n75 ＋ n50 的結論**
- 兩個老師強度下，`jsrl` 都是最強、最穩定的基線，而且老師用量最少。老師越弱，`jsrl` 領先 `soft_lqbc` 越多（AUC 差 0.065 → 0.340）。
- 推測：JSRL 靠的是**狀態分布**：老師開前段，讓學生從接近終點的地方開始練，就算老師只有 6.6% 也夠用；`soft_lqbc` 靠的是**模仿老師的動作**，老師越弱，能學的東西越少。所以要贏 JSRL，新方法很可能要同時利用「老師帶學生到後段」這個機制。
