# exp_002（td3_25pct）：PegInsertionSide-v1 換成 RL（TD3）老師，Soft LQBC 反超 JSRL

> 狀態：✅ 完成（2026-12-19 13:20，20/20 runs，0 failed、無 NaN；共用純 SAC 4/4 於 2026-12-18 完成）。計畫：[`roadmap/exp_002_td3_teacher.md`](../../../roadmap/exp_002_td3_teacher.md)。
> 重畫：`EXP_002_TAG=td3_25pct bash scripts/run_exp_002.sh plot`

![exp_002 td3_25pct](fig_exp_002.png)

## 問題

`exp_002`（BC 老師 `peg_bc25`，26.4%）中 `jsrl` 的 AUC 明顯最高；但在 `StackCube-v1` 換成 RL 老師（`exp_001/18pctRL`）後，`soft_lqbc` 反而比 `jsrl` 早起飛。本子實驗在**同一個任務**（`PegInsertionSide-v1`）、**強度相近**的老師下，只把老師從 BC 換成 RL（TD3），檢驗：

1. 5 種方法的相對排序是否改變（特別是 `soft_lqbc` vs `jsrl`）。
2. RL 老師是否降低 `soft_lqbc` / `lqbc` 的冷啟動門檻。
3. 各方法是否超越老師、是否在樣本效率上勝過純 online RL（`sac`）。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `PegInsertionSide-v1`，`sparse` 獎勵，`pd_joint_delta_pos`（43 維 state、8 維 action），$H=100$，`ignore_terminations=True` |
| 老師 | `teachers/peginsertionside/peg_td3_25pct.pt`：TD3（actor `256×256`、LayerNorm twin critic、$\gamma=0.95$）以 `normalized_dense` 獎勵從頭訓練，在第 3,650,048 步早停取得；512 eps（`eval_seed=90000`）驗證 **success_at_end 22.1%、success_once 25.0%**。確定性黑盒查詢、不加雜訊 |
| 對照老師（原 exp_002） | `peg_bc25.pt`：BC（`1024×3` MLP，900 條 RL demo）訓練快照，26.4% end／27.5% once |
| 離線資料 | 無（zero-demo） |
| 步數 / 環境數 | 4,000,000 步 / 256 個平行環境 |
| Seeds | 4（`0, 1, 2, 3`） |
| 學習器 | SAC：Tanh-Gaussian actor（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm critic（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`policy_delay=1`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-8.0`）、`backup_entropy=False`；與原 exp_002 完全相同 |
| 探索 | 學生動作 $a \sim \pi(\cdot \mid s)$；`e1`、`jsrl` 被分配給老師的步數改由 $a^T = \pi^T(s)$ 執行 |
| 評估 | 每 50k 步評估 128 episodes，只用學生的確定性均值 $\mu_\pi(s)$；主指標 `eval/success_rate`（`success_at_end`） |
| 運算 | 3080 Ti server，GPU 1，`taskset -c 0-9`，同時 2 個 run |

**指標定義**

| 符號 | 定義 |
|---|---|
| $\text{SR}_k$ | 第 $k$ 次評估的成功率（`success_at_end`），$k = 1, \dots, 80$，對應第 $50\text{k} \cdot k$ 步 |
| AUC | 曲線平均 $\frac{1}{80}\sum_{k=1}^{80} \text{SR}_k$（越大代表越早學會） |
| last-5 | 最終成功率 $\frac{1}{5}\sum_{k=76}^{80} \text{SR}_k$（3.8M–4.0M 步） |
| 成功啟動 | last-5 $\ge 0.5$ 的 seed 數 |
| $s_T$ | 老師 512-ep 驗證成功率 $= 0.221$ |
| $N^T$ | 老師執行總步數（環境中實際由 $a^T$ 推進的步數） |
| $\Delta_{A,B}$ | 同 seed 配對差 $\frac{1}{4}\sum_{i=0}^{3}(m_A^{(i)} - m_B^{(i)})$，$m$ 為 AUC 或 last-5 |

## 組別

| 組別 | 老師怎麼用 | 老師執行 | 角色 |
|---|---|---|---|
| `soft_lqbc` | actor 目標 $= \text{SAC} + \lambda_2 \cdot \frac{1}{\lvert B \rvert}\sum_{s \in B} \sigma\!\left(\frac{\Delta Q(s)}{T}\right) \lVert \mu_\pi(s) - a^T \rVert_2^2$，$\Delta Q(s) = \min_i Q_i(s, a^T) - \min_i Q_i(s, \mu_\pi(s))$，$T=0.3$，$\lambda_2=1.0$ | 0% | 實驗組（ours） |
| `lqbc` | 同上，權重改為硬門檻 $\mathbf{1}[\Delta Q(s) > 0]$ | 0% | 實驗組（ours） |
| `e1` | episode 以機率 $p_r = p_0(1-\text{EMA}_r)$ 交給老師執行，$p_0=0.6$，每 5 個 episode 1 個 probe，$\alpha_{\text{EMA}}=0.02$ | 自適應 | 對照組 |
| `jsrl` | 每個 episode 前 $h$ 步老師執行；$h$ 從 100 起，每 20-episode 視窗回報不低於最佳的 90% 時減 10 | 前綴遞減 | 對照組 |
| `tgrl` | 主 actor $= \text{SAC} + \beta(\lVert \mu_\pi - a^T \rVert^2 + Q^{\text{BC}})$，另有純 RL 輔助 actor，全域 $\beta$ 自適應（初始 1.0、步長 0.01、上限 2.0） | 0% | 對照組 |
| `sac` | 不用老師（`runs/tmp2/exp_002_sac/main`，BC 老師版與本版共用） | 0% | 下限 |

## 結果

| 組別 | 成功啟動 | AUC | last-5 | $N^T$ | 老師查詢 |
|---|---|---|---|---|---|
| `soft_lqbc`（ours） | 4/4 | **0.660 ± 0.019** | **0.959 ± 0.011** | 0 | 4.00M |
| `e1` | 4/4 | 0.651 ± 0.013 | 0.949 ± 0.029 | 0.49M | 0.49M |
| `jsrl` | 4/4 | 0.585 ± 0.010 | 0.957 ± 0.012 | 0.28M | 0.28M |
| `lqbc`（ours） | 4/4 | 0.542 ± 0.043 | 0.928 ± 0.053 | 0 | 4.00M |
| `tgrl` | 2/4 | 0.166 ± 0.191 | 0.369 ± 0.428 | 0 | 255.36M |
| `sac` | 0/4 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 0 |

mean ± sample SD，n = 4 seeds。每個 seed 的數值見 [`results.md`](results.md)／[`results.json`](results.json)：

| 組別 | AUC（s0, s1, s2, s3） | last-5（s0, s1, s2, s3） |
|---|---|---|
| `soft_lqbc` | 0.642, 0.684, 0.667, 0.648 | 0.952, 0.950, 0.973, 0.963 |
| `lqbc` | 0.515, 0.595, 0.501, 0.557 | 0.930, 0.978, 0.948, 0.855 |
| `e1` | 0.647, 0.667, 0.656, 0.636 | 0.967, 0.980, 0.923, 0.925 |
| `jsrl` | 0.581, 0.579, 0.580, 0.599 | 0.964, 0.969, 0.944, 0.950 |
| `tgrl` | 0.001, 0.314, 0.347, 0.001 | 0.000, 0.694, 0.783, 0.000 |

**與 BC 老師版（`peg_bc25`，[`../summary.md`](../summary.md)）對照（AUC，n = 4）**

| 組別 | BC 老師（26.4%） | TD3 老師（22.1%） | 變化 |
|---|---|---|---|
| `soft_lqbc` | 0.525 ± 0.067 | 0.660 ± 0.019 | **+0.135** |
| `lqbc` | 0.271 ± 0.215（3/4） | 0.542 ± 0.043（4/4） | **+0.271** |
| `e1` | 0.496 ± 0.054 | 0.651 ± 0.013 | +0.155 |
| `jsrl` | **0.664 ± 0.033** | 0.585 ± 0.010 | **−0.079** |
| `tgrl` | 0.000（0/4） | 0.166 ± 0.191（2/4） | +0.166 |

## 判讀（照計畫 §5）

1. **超越老師**（last-5 $\ge s_T + 0.05 = 0.271$ 且 ≥ 3/4 seeds $> s_T$）：`soft_lqbc`、`lqbc`、`e1`、`jsrl` **成立**（4/4 seeds 都在 0.85 以上）；`tgrl` **不成立**（平均 0.369，但只有 2/4 seeds 超過 0.221）。
2. **兩兩勝負（同 seed 配對，$\lvert\Delta\rvert \ge 0.03$ 且 ≥ 3/4 同向）**：

   | 比較 | AUC $\Delta$ | last-5 $\Delta$ | 判定 |
   |---|---|---|---|
   | `soft_lqbc` vs `jsrl` | **+0.076（4/4）** | +0.003（2/4） | **`soft_lqbc` 勝（AUC）**，最終相當 |
   | `soft_lqbc` vs `e1` | +0.009（3/4） | +0.011（2/4） | 相當 |
   | `soft_lqbc` vs `lqbc` | +0.118（4/4） | +0.032（3/4） | `soft_lqbc` 勝 |
   | `e1` vs `jsrl` | +0.067（4/4） | −0.008（2/4） | `e1` 勝（AUC） |
   | `lqbc` vs `jsrl` | −0.043（3/4） | −0.029（2/4） | `jsrl` 勝（AUC） |
   | `lqbc` vs `e1` | −0.110（4/4） | −0.021（3/4） | `e1` 勝（AUC） |
   | 其餘四組 vs `tgrl` | +0.38 ~ +0.50（4/4） | +0.56 ~ +0.59（4/4） | 其餘四組都勝 |

   對照 BC 老師版：`soft_lqbc` vs `jsrl` 的 AUC 配對差為 −0.139（4/4，`jsrl` 勝）。**換成 RL 老師後，同一對比較的勝負方向翻轉。**
3. **穩定性**：`soft_lqbc`、`lqbc`、`e1`、`jsrl` 皆 4/4 成功啟動；`tgrl` 2/4。AUC 的 SD 最小是 `jsrl`（0.010）與 `e1`（0.013），`soft_lqbc` 0.019；last-5 的 SD 最小是 `soft_lqbc`（0.011）。`lqbc` 從 BC 版的 3/4 變成 4/4。
4. **RL 老師 vs. BC 老師**：三個會用 Q 值判斷或自適應調整的方法（`soft_lqbc`、`lqbc`、`e1`）AUC 都上升 0.14–0.27，只有 `jsrl` 下降 0.079；最終成功率（除 `tgrl`）兩版都在 0.93–0.96，差別集中在學得快慢。
5. **贏過純 online RL**：`sac` 4/4 seeds 全為 0；`soft_lqbc`、`lqbc`、`e1`、`jsrl` 的 AUC 都比 `sac` 高 0.54 以上（4/4）**成立**。`tgrl` 配對差平均 +0.166，但 s0、s3 只有 +0.001，實質上只有 2/4 學起來。

## 結論

1. 在 `PegInsertionSide-v1` 上只把老師從 BC 換成強度相近的 RL 老師，**`soft_lqbc` 就從輸 `jsrl` 0.139 變成贏 0.076（AUC，4/4 seeds）**，最終成功率兩者仍相當（約 0.96）。
2. 這和 `StackCube-v1` 的結果方向一致：BC 老師 n75 時 `jsrl` AUC 0.754 > `soft_lqbc` 0.689；換成 RL 老師 18pctRL 後 `soft_lqbc` 0.767 > `jsrl` 0.652（見 [`../../exp_001/18pctRL/results.md`](../../exp_001/18pctRL/results.md)）。**兩個任務都出現「RL 老師利於 Q-filter 類方法、BC 老師利於 JSRL」的翻轉。**
3. `soft_lqbc` 與 `e1` AUC 相當，但 `soft_lqbc` 完全不讓老師執行（$N^T=0$），`e1` 要老師實際執行 0.49M 步。

## 限制

1. 兩個老師強度不完全相同：TD3 22.1%／25.0% vs BC 26.4%／27.5%（end／once）。RL 老師反而**較弱**，三個方法卻都變好，較難用強度解釋；但 `jsrl` 的下降有一部分可能來自老師變弱（**推測**）。
2. 「RL 老師的動作和 critic 的方向較一致，所以較常通過 Q-filter」是**推測**，尚未驗證；可用 `soft_lqbc` 在兩種老師下的接受率 $\frac{1}{\lvert B\rvert}\sum_{s\in B}\sigma(\Delta Q(s)/T)$ 曲線檢查。
3. `jsrl` 在本版只讓老師執行 0.28M 步（BC 版 0.44M），放手較快，可能是前期較慢的原因之一（**推測**）。
4. 只有一個任務、一個老師強度、4 seeds；BC 老師版是在另一台機器上跑的，ManiSkill GPU 模擬不保證逐位元重現，跨版本比較不是配對比較。
5. RL 老師是 TD3、學生是 SAC（刻意使用不同演算法以符合黑盒老師設定）；老師演算法本身的影響沒有做消融。
6. 老師訓練用了一次重啟：以 20% 目標起跑的版本在 1M 步、尚無候選時停止，改以 25% 目標重跑（同 seed 42），不影響最後選出的老師。

原始資料：`runs/tmp2/exp_002_td3_25pct/main/`（老師訓練：`runs/tmp2/exp_002_td3_25pct/teacher/`）；純 SAC：`runs/tmp2/exp_002_sac/main/`；W&B group `exp_002-peginsertionside-td3_25pct-4m`、`exp_002-peginsertionside-sac-4m`。
