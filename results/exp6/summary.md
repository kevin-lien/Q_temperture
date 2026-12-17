# exp6：SAC 下的 Hard / Soft Live Q-filter BC（效能與 BC Accept Rate 分析）

> 狀態：✅ 完成（2026-12-17 20:08，44/44 runs 全部完成、無 NaN）。計畫：[`roadmap/exp6_sac_lqbc.md`](../roadmap/exp6_sac_lqbc.md)。
> 重畫：`CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python experiments/exp6_sac_lqbc_plot.py --root runs/tmp2/exp6-sac-lqbc/main --out-dir results/exp6`

![exp6 Overview](fig_exp6_overview.png)

![exp6 Accept Rate Overlay](fig_exp6_accept_overlay.png)

## 問題

1. **效能 vs. 老師強度**：在 **SAC** 骨幹、零預載 demo 的稀疏獎勵 `StackCube-v1` 上，橫跨 5 位不同強度的 BC 老師（`n50` 6.6% → `n200` 48.8%），`lqbc` 與 `soft_lqbc` 相對純 `sac` 能帶來多少加速與最終提升？`soft_lqbc` 能否勝過硬門檻 `lqbc`？
2. **BC Accept Rate 動態**：硬門檻接受率 $\mathbb{E}[\mathbf{1}[\Delta Q > 0]]$ 與軟權重 $\sigma(\Delta Q / T)$ 的均值與標準差在訓練過程中如何隨老師強度變化？Q-filter 是前期就有效篩選，還是前期接近隨機、後期才關掉弱老師 BC？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（48 維 state，4 維 action），$H=50$，`ignore_terminations=True` |
| 老師（5 位，`teachers/exp5_demo_count/`） | `n50`（6.6%）、`n75`（15.0%）、`n100`（24.0%）、`n150`（37.7%）、`n200`（48.8%）；確定性查詢、不加雜訊、不執行動作（$N^T=0$） |
| 離線資料（預載 demo） | 無（zero-demo，純線上查詢老師存入 `GPULabelBuffer`） |
| 步數與環境數 | `max_steps = 3,000,000`，`num_envs = 256` |
| Seeds | 4 seeds（`0, 1, 2, 3`） |
| 學習器 | SAC：Tanh-Gaussian actor（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm critic（`256×256`）、自動調整 $\alpha$（`initial_alpha=0.05`，`target_entropy=-4.0`）、`backup_entropy=False`、$\gamma=0.99$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`lambda2=1.0` |
| Soft Q-filter 溫度 $T$ | 由 Stage 1 校準鎖定為 **$T = 0.3$**（Stage 1 `n100` s0：`T=0.3` 達 AUC `0.701` / last-5 `0.936`、`sw_std=0.22–0.26`；`T=0.8` 達 AUC `0.714` / last-5 `0.930`、`sw_std=0.18–0.23`） |
| 探索 | SAC 隨機採樣 $a \sim \pi(\cdot \mid s)$（前 10k 步均勻隨機）；BC 與 Q-filter 比較確定性均值 $\mu_\pi(s)$ |
| 評估 | 每 50k 步評估 128 episodes（純學生 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`），副指標 `eval/success_once` |

*(註：Stage 1a 發現 `log_std_max=2.0` 時，早期 $Q \approx 0$ 階段熵最大化會將 `policy_std` 推升至 `1.28`，導致訓練 rollout 幾乎完全無法觸發稀疏獎勵。鎖定 `log_std_max=-1.6`（$\sigma \le 0.20$）與 `log_std_init=-2.0` 後，SAC+LQBC 在所有組別皆能穩定啟動並學會任務。)*

## 組別

| 組別 | 老師執行 | Actor 目標 | 角色 | Runs |
|---|---|---|---|---|
| `sac` | 0% | 標準 SAC（無 BC） | 無老師下限（5 位老師共用） | 4 |
| `lqbc` | 0% | $\text{SAC} + \lambda_2\,\frac{1}{|B_{\text{BC}}|}\sum \mathbf{1}[\Delta Q > 0]\,\|\mu_\pi(s) - a^T\|_2^2$ | 實驗組（Hard Q-filter） | 20 |
| `soft_lqbc` | 0% | $\text{SAC} + \lambda_2\,\frac{1}{|B_{\text{BC}}|}\sum \sigma(\Delta Q / 0.3)\,\|\mu_\pi(s) - a^T\|_2^2$ | 實驗組（Soft Q-filter） | 20 |

## 結果

完整數值表見 [`results.md`](results.md) 與 [`results.json`](results.json)。所有指標為 4 seeds 的 `mean ± sample SD`。

| 老師 | 老師成功率 | 組別 | 成功啟動 seeds（last-5 ≥ 0.5） | 曲線平均 AUC | 最終成功率 (last-5) | 前期 Hard Accept (≤200k) | 後期 Hard Accept (2M–3M) | 後期 Soft Weight (2M–3M) |
|---|---|---|---|---|---|---|---|---|
| — | — | `sac` | 0/4 | `0.000 ± 0.000` (n=4) | `0.000 ± 0.000` (n=4) | — | — | — |
| `n50` | 6.6% | `lqbc` | 0/4 | `0.004 ± 0.003` (n=4) | `0.011 ± 0.018` (n=4) | `0.281` | `0.140 ± 0.006` (n=4) | `0.419 ± 0.066` (n=4) |
| `n50` | 6.6% | `soft_lqbc` | **3/4** | **`0.324 ± 0.220`** (n=4) | **`0.687 ± 0.425`** (n=4) | `0.410` | `0.146 ± 0.023` (n=4) | `0.241 ± 0.074` (n=4) |
| `n75` | 15.0% | `lqbc` | 3/4 | `0.406 ± 0.286` (n=4) | `0.682 ± 0.455` (n=4) | `0.258` | `0.130 ± 0.008` (n=4) | `0.230 ± 0.086` (n=4) |
| `n75` | 15.0% | `soft_lqbc` | **4/4** | **`0.689 ± 0.048`** (n=4) | **`0.930 ± 0.016`** (n=4) | `0.419` | `0.155 ± 0.014` (n=4) | `0.244 ± 0.013` (n=4) |
| `n100` | 24.0% | `lqbc` | 3/4 | `0.405 ± 0.293` (n=4) | `0.656 ± 0.439` (n=4) | `0.236` | `0.129 ± 0.027` (n=4) | `0.242 ± 0.152` (n=4) |
| `n100` | 24.0% | `soft_lqbc` | **4/4** | **`0.688 ± 0.067`** (n=4) | **`0.925 ± 0.023`** (n=4) | `0.385` | `0.125 ± 0.021` (n=4) | `0.203 ± 0.039` (n=4) |
| `n150` | 37.7% | `lqbc` | 4/4 | `0.454 ± 0.048` (n=4) | `0.878 ± 0.024` (n=4) | `0.261` | `0.128 ± 0.016` (n=4) | `0.177 ± 0.024` (n=4) |
| `n150` | 37.7% | `soft_lqbc` | **4/4** | **`0.715 ± 0.047`** (n=4) | **`0.927 ± 0.016`** (n=4) | `0.390` | `0.133 ± 0.012` (n=4) | `0.210 ± 0.029` (n=4) |
| `n200` | 48.8% | `lqbc` | 4/4 | `0.561 ± 0.178` (n=4) | `0.868 ± 0.093` (n=4) | `0.224` | `0.123 ± 0.016` (n=4) | `0.175 ± 0.019` (n=4) |
| `n200` | 48.8% | `soft_lqbc` | **4/4** | **`0.734 ± 0.040`** (n=4) | **`0.935 ± 0.011`** (n=4) | `0.390` | `0.113 ± 0.020` (n=4) | `0.180 ± 0.034` (n=4) |

### 同 seed 配對差（`soft_lqbc − lqbc`）

| 老師 | AUC 差值 | AUC `soft` 勝出 | Last-5 差值 | Last-5 `soft` 勝出 | `lqbc` 各 seed last-5 | `soft_lqbc` 各 seed last-5 |
|---|---|---|---|---|---|---|
| `n50` | `+0.320` | **4/4** | `+0.677` | **4/4** | `0.000, 0.000, 0.005, 0.038` | `0.052, 0.866, 0.930, 0.902` |
| `n75` | `+0.283` | **4/4** | `+0.248` | **3/4** | `0.908, 0.891, 0.000, 0.930` | `0.945, 0.909, 0.939, 0.927` |
| `n100` | `+0.284` | **3/4** | `+0.269` | **3/4** | `0.894, 0.000, 0.911, 0.819` | `0.936, 0.900, 0.911, 0.952` |
| `n150` | `+0.261` | **4/4** | `+0.048` | **4/4** | `0.866, 0.850, 0.895, 0.902` | `0.941, 0.912, 0.912, 0.941` |
| `n200` | `+0.172` | **3/4** | `+0.067` | **4/4** | `0.730, 0.909, 0.906, 0.927` | `0.931, 0.939, 0.922, 0.947` |

## 判讀（依 `roadmap/exp6_sac_lqbc.md` §6 事先定好的標準）

1. **標準 1（Q-filter 有效加速，AUC 高於 `sac` ≥ `+0.05` 且 ≥ 3/4 seeds 勝出）**：
   - **`soft_lqbc`：5/5 老師全部成立**（連極弱老師 `n50` 6.6% 也達 `+0.324` AUC、4/4 seeds 勝出；`n75..n200` 皆達 `+0.688` 至 `+0.734`）。
   - **`lqbc`：4/5 老師成立**（`n75, n100, n150, n200` 成立；`n50` 為 `+0.004`，不成立）。
2. **標準 2（`n50` 極弱老師不劣化，`lqbc` last-5 ≥ `sac` − 0.05）**：
   - **成立**（`lqbc` `0.011` ≥ `0.000 − 0.05`；而 `soft_lqbc` 更突破至 `0.687 ± 0.425`，3/4 seeds 成功啟動並收斂到 `86.6%–93.0%`）。
3. **標準 3（H2：後期 2.0M–3.0M accept rate 隨老師強度單調遞增，Spearman $\rho \ge 0.8$）**：
   - **不成立（方向相反）**。後期 hard accept rate 的 Spearman $\rho = -1.00$（`n50: 0.140 > n75: 0.130 > n100: 0.129 > n150: 0.128 > n200: 0.123`），後期 soft weight 的 Spearman $\rho = -0.80$（`n50: 0.241, n75: 0.244, n100: 0.203, n150: 0.210, n200: 0.180`）。
   - 同時檢視 **H1（前期隨機期）**：**大致成立**——前 200k 步 `soft_weight_mean` 在所有老師皆穩定於 `0.490–0.500`（與老師強弱無關），`accept_rate_hard` 亦不隨老師強弱變化（`lqbc` 約 `0.22–0.28`，`soft_lqbc` 約 `0.39–0.42`）。
4. **標準 4（Soft vs. Hard 勝負：≥ 3/5 老師呈現 ≥ 3/4 seeds 同向領先且差值 ≥ `0.03`）**：
   - **`soft_lqbc` 全面勝出（5/5 老師於 AUC 與 last-5 皆達標）**。H3 預測弱老師後期 soft 可能略輸 hard 的擔憂**並未發生**；相反地，在最弱的 `n50`、`n75`、`n100` 上 `soft_lqbc` 的優勢最大。

## 結論

1. **Soft Q-filter（`T = 0.3`）在 SAC + 零 demo 稀疏獎勵上顯著優於 Hard Q-filter**：跨 5 位老師、`4` seeds（共 20 組配對），`soft_lqbc` 在 5/5 老師的 AUC（`+0.172` 至 `+0.320`）與最終成功率（`+0.048` 至 `+0.677`）全部勝出，並以 19/20 runs 成功啟動收斂（`n75..n200` 全數 16/16 seeds 穩定達 `92.5%–93.5%`，連 `n50` 6.6% 弱老師也解開 3/4 seeds）。
2. **為何 `soft_lqbc` 遠比 `lqbc` 穩定（機制觀察）**：在 critic 尚未見過正獎勵的前期（≤100k 步，$|\Delta Q| \approx 0.001$），由於 actor 已經在最大化 $Q$，未收斂的 critic 略微偏好 $\mu_\pi(s)$，導致硬門檻 $\mathbf{1}[\Delta Q > 0]$ 僅接受 `17%–29%` 的老師標籤、過早丟棄 `71%–83%` 的啟動訊號，使 `lqbc` 在弱／中老師上出現雙峰失敗（`n50` 0/4、`n75` 與 `n100` 各 1/4 seeds 永遠停在 `0%`）。相對地，`soft_lqbc` 在 $|\Delta Q| \ll T$ 時自動提供平滑的 $\sigma(\Delta Q / T) \approx 0.50$ 前期暖啟動，待 $Q$ 成長至 $+50\text{–}+95$（$|\Delta Q| \sim 0.5\text{–}1.5$）後再自動銳化至 `0.18–0.24` 權重、讓 RL 接管並超越老師。
3. **後期 Accept Rate 並未隨老師變強而上升**：當學生收斂至 `92%–94%`（遠強於包含 `n200` 48.8% 在內的所有老師）時，硬接受率普遍收斂到 `0.11–0.15` 的低檔，且弱老師略高於強老師。推測原因包括：(a) `n50` 未收斂 seed 的 $Q$ 尺度仍小，使 $\Delta Q$ 接近 0；(b) 即使在皆已收斂的組別（`n75` vs `n200`），弱老師的動作更偏離學生分布（OOD），較容易偶發 critic 高估而使 $\Delta Q > 0$（此點屬推測，尚未進一步消融驗證）。

## 限制

- 每組 4 seeds；`n50` 的 `soft_lqbc` 仍有 1/4 seed 未啟動（`s0 = 0.052`），導致 SD 較大（`0.687 ± 0.425`）。
- 本實驗在 Stage 1a 調整了 SAC 的 `log_std_max = -1.6`（$\sigma \le 0.20$）與 `log_std_init = -2.0` 以避免早期零獎勵階段探索雜訊發散；若換成其他任務或更大的 `log_std_max`，結論需重新確認。
- 僅驗證單一任務（`StackCube-v1`）與鎖定溫度 $T = 0.3$；後期弱老師 accept rate 略高於強老師的 OOD 高估解釋仍屬推測。

原始 run 資料位置：`runs/tmp2/exp6-sac-lqbc/main/`（Stage 1b 溫度比較在 `runs/tmp2/exp6-sac-lqbc/calib_soft/`）。
