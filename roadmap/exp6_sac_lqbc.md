# exp6：SAC 下的 Hard / Soft Live Q-filter BC（效能與 BC Accept Rate 分析）

> 狀態：📝 計畫已寫好（2026-12-16）。**尚未開始實作與執行**。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過才上 GPU）。
> 原始 run 放 `runs/tmp2/exp6-sac-lqbc/`；成果放 `results/exp6/`。

---

## 1. 問題與假設

### 主問題
1. **效能 vs. 老師強度**：在 **SAC** 骨幹、零預載 demo 的稀疏獎勵 `StackCube-v1` 上，橫跨 5 種不同強度的 BC 老師（`n50` 6.6% → `n200` 48.8%），`lqbc` 與 `soft_lqbc` 相對純 `sac` 能帶來多少加速與最終提升？`soft_lqbc` 能否勝過硬門檻 `lqbc`？
2. **BC Accept Rate 動態**：硬門檻接受率 $\mathbb{E}[\mathbf{1}[\Delta Q > 0]]$ 與軟權重 $\sigma(\Delta Q / T)$ 的平均值、標準差在訓練過程中如何隨老師強度變化？Q-filter 是前期就有效篩選，還是前期接近隨機、後期才發揮「自動關掉弱老師 BC」的作用？

### 事先定好的假設（跑完不改；未驗證的原因寫「推測」）
| 代號 | 假設 | 依據 |
|---|---|---|
| H1 | **前期隨機期**：critic 尚未收斂前（前期），不論老師強弱（`n50` vs `n200`），hard accept rate 與 soft mean weight 都會落在相近的區間（約 0.3–0.5），實質上提供溫和的 BC 啟動訊號 | exp2 / exp5 觀察到前期 LQBC 接受率接近隨機 |
| H2 | **後期單調性**：隨著學生學會任務，BC accept rate 會隨老師變弱而**更早下降、降到更低**（`n50 < n75 < n100 < n150 < n200`），因為學生 $Q(s, \mu_\pi(s))$ 更快超過弱老師 $Q(s, a^T)$ | 弱老師在更多狀態下不如學生 |
| H3 | **Soft vs. Hard 權衡**：在適當校準的 $T$ 下，`soft_lqbc` 前期梯度更平滑；但在極弱老師（`n50`、`n75`）後期，若 $T$ 偏大導致 $\Delta Q < 0$ 仍有殘留權重，`soft_lqbc` 的最終成功率可能略低於硬關斷的 `lqbc` | $\sigma(\Delta Q / T) > 0$ 無法像指示函數完全歸零 |
| H4 | **相對純 SAC 的門檻**：老師強到一定程度（預期 `n100` 以上）時，`lqbc` / `soft_lqbc` 應顯著快於純 `sac`；極弱老師（`n50` 6.6%）下，若 Q-filter 有效拒絕爛標籤，`lqbc` 至少不應比純 `sac` 差 | Q-filter 應防止弱老師拉低學生 |

---

## 2. 核心設計決策

1. **折扣因子 $\gamma = 0.99$（鎖定）**
   - 在 50 步稀疏獎勵 `StackCube-v1` 中，$\gamma = 0.9$ 會讓第 0 步與第 30 步的 $Q$ 尺度相差約 25 倍，使單一固定溫度 $T$ 在同一個 episode 的前段與後段表現截然不同。
   - $\gamma = 0.99$ 讓整個 50 步內的 $\Delta Q$ 尺度近乎一致（前段只比後段小約 1.35 倍），更適合研究 `soft_lqbc` 的溫度 $T$ 與 accept rate，且符合標準 SAC 設定。
2. **Twin Critic 聚合方式：沿用 `min(Q1, Q2)`**
   $$\Delta Q(s) = \min\big(Q_1(s, a^T),\, Q_2(s, a^T)\big) - \min\big(Q_1(s, \mu_\pi(s)),\, Q_2(s, \mu_\pi(s))\big)$$
   - 與 SAC 自身的 actor 目標（最大化 $\min(Q_1, Q_2) - \alpha \log \pi$）完全一致。
   - 由於 `lqbc` 中老師不執行（$N^T = 0$），$(s, a^T)$ 對 critic 而言是 OOD 動作；取 `min` 具備保守下界效果，可抑制單一 critic 過度高估弱老師 OOD 動作而誤放行 BC。
3. **SAC 的 BC 動作與 Q 比較對象：使用確定性均值 $\mu_\pi(s)$**
   - BC loss 為 $\|\mu_\pi(s) - a^T\|_2^2$，Q-filter 比較 $Q(s, a^T)$ 與 $Q(s, \mu_\pi(s))$，避免把隨機採樣雜訊混進 Q-filter 判斷與 MSE 目標。
4. **溫度 $T$ 的決定方式（兩階段先校準）**
   - 不盲猜 $T$：在 Stage 1（`n100`、seed 0）先跑 `sac` 與 `lqbc`，讀取訓練中段（500k、1.5M 步）的 $|\Delta Q|$ 分位數（`p25 / p50 / p75`），取 **$T \approx \text{p50}(|\Delta Q|)$** 作為基準（典型好標籤得權重 $\sigma(1) \approx 0.73$，典型壞標籤得 $\sigma(-1) \approx 0.27$），並於 `n100` seed 0 驗證 1–2 個候選 $T$ 後鎖定，再跑全部 5 個老師 × 4 seeds。

---

## 3. 實驗設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（4 維動作，48 維 state），$H = 50$，`ignore_terminations=True` |
| 老師（5 位，皆在 `teachers/exp5_demo_count/`） | `stackcube_n50.pt`（6.6% end / 7.8% once）、`stackcube_n75.pt`（15.0% / 19.7%）、`stackcube_n100.pt`（24.0% / 29.1%）、`stackcube_n150.pt`（37.7% / 45.5%）、`stackcube_n200.pt`（48.8% / 57.0%）；全部確定性查詢、不加雜訊 |
| 離線資料（預載 demo） | **無**（zero-demo，純線上老師標籤） |
| 學習器骨幹 | **SAC**：twin LayerNorm critic（256×256）、自動調整熵溫度 $\alpha$、`backup_entropy=False`、$\gamma = 0.99$、`lr = 3e-4`、`utd = 0.125`、`batch_size = 256`、`bc_batch_size = 128`、`lambda2 = 1.0`（Stage 1 檢查 `|rl_loss| : |bc_loss|` 後鎖定） |
| 步數與環境數 | `max_steps = 3,000,000`，`num_envs = 256` |
| Seeds | 4 seeds（`0, 1, 2, 3`） |
| 評估 | 每 50k 步評估 128 episodes（純學生確定性均值 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`），副指標 `eval/success_once` |
| 運算與紀錄 | 只用 GPU 1、CPU 綁 `taskset -c 0-9`、最多 2 個並發、detached 執行、全程記 W&B（group：`exp6-sac-lqbc-calib`、`exp6-sac-lqbc-3m`） |

---

## 4. 組別

| 組別 | 老師執行 | Actor 目標 | 角色 | Run 數（4 seeds） |
|---|---|---|---|---|
| `sac` | 0% | 標準 SAC（無 BC） | 無老師下限（與老師無關，5 位老師共用） | 4 |
| `lqbc` | 0% | $\text{SAC} + \lambda_2\,\frac{1}{|B_{\text{BC}}|}\sum \mathbf{1}[\Delta Q > 0]\,\|\mu_\pi(s) - a^T\|_2^2$ | 實驗組（Hard Q-filter） | 5 × 4 = 20 |
| `soft_lqbc` | 0% | $\text{SAC} + \lambda_2\,\frac{1}{|B_{\text{BC}}|}\sum \sigma(\Delta Q / T)\,\|\mu_\pi(s) - a^T\|_2^2$ | 實驗組（Soft Q-filter，$T$ 由 Stage 1 鎖定） | 5 × 4 = 20 |
| **總計（主實驗）** | | | | **44 runs** |

*(註：所有組別在 `bc` minibatch 上都以整個 $|B_{\text{BC}}|$ 取平均，使後期接受率下降時有效 BC 梯度自然衰減。)*

---

## 5. 必記診斷指標（每次評估輸出至 `metrics.jsonl` 與 W&B）

- `bc/accept_rate_hard`：batch 中 $\Delta Q > 0$ 的比例（`lqbc` 與 `soft_lqbc` 兩組都要記）
- `bc/soft_weight_mean`、`bc/soft_weight_std`：$\sigma(\Delta Q / T)$ 的均值與標準差（若 `std` 接近 0 代表 $T$ 過大、沒有區分力）
- `bc/q_gap_mean`、`bc/q_gap_p25`、`bc/q_gap_p50`、`bc/q_gap_p75`：$\Delta Q$ 與 $|\Delta Q|$ 的分布分位數
- `bc/rl_loss`、`bc/bc_loss`、`sac/alpha`、`sac/entropy`：確認 RL 項與 BC 項尺度平衡、沒有 NaN 或熵塌陷

---

## 6. 判讀標準（事先定好，跑完不改）

1. **Q-filter 有效加速（對比 `sac`）**：對某老師而言，若 `lqbc` 或 `soft_lqbc` 在 4 seeds 上的曲線平均成功率（AUC）高於 `sac` 至少 `+0.05` 且至少 3/4 seeds 勝出，判定「該老師下有效加速」。
2. **極弱老師不劣化（`n50`）**：`lqbc` 最終成功率（last-5 eval mean）不低於 `sac` 超過 `0.05`，判定 Q-filter 成功避免弱老師拖累。
3. **H2（Accept rate 隨老師強度單調）**：在訓練後段（2.0M–3.0M 步平均），hard accept rate（以及 soft mean weight）隨老師強度呈現單調遞增（Spearman $\rho \ge 0.8$ across `n50..n200`）。
4. **Soft vs. Hard 勝負**：以同 seed 配對差（`soft_lqbc − lqbc`）看曲線平均與最終成功率；若跨 5 位老師中至少 3 位老師呈現 ≥ 3/4 seeds 同向領先且差值 $\ge 0.03$，判定該方勝出，否則判定兩者相當。

---

## 7. 步驟表

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S1 程式與 CPU 測試 | 實作 SAC + `lqbc` / `soft_lqbc` 訓練與診斷指標（`experiments/exp6_sac_lqbc*.py`）與 unit tests | CPU 上（GPU 藏起來）所有 unit tests 通過，確認 `min(Q1, Q2)`、$\sigma(\Delta Q / T)$、gradient flow 與無 NaN |
| S2 Smoke | `n100` seed 0 跑短測試（100k 步） | 正常結束、有 eval 與 W&B 紀錄、無 NaN、所有 `bc/*` 診斷指標有值 |
| S3 Stage 1 校準（定 $T$） | `n100` seed 0 跑完整 3M 步：`sac` + `lqbc`，讀 $|\Delta Q|$ 分位數並測試 2 個候選 $T$ 的 `soft_lqbc` | 確認 `|rl_loss| : |bc_loss|` 合理、選出 `soft_weight_std` 有區分力且不退化成 0.5 或 0/1 的單一 $T$ 並鎖定 |
| S4 Stage 2 主實驗 | 跑完剩餘主實驗（總計 44 runs，扣除 Stage 1 已完成的 `n100` seed 0 可直接沿用），2 並發 detached 跑在 GPU 1 | 44/44 runs 正常完成、無 NaN |
| S5 畫圖與報告 | 產出 `results/exp6/` 的圖（效能＋accept rate 2×5 總覽圖、跨老師 accept rate 疊圖、summary 表）與 `results/exp6/summary.md`，並更新 `results/README.md` | 逐條依 §6 判讀標準完成分析並通過 review |

---

## 8. 預計時間

- **S1 + S2（程式＋CPU 測試＋Smoke）**：約 30–45 分鐘
- **S3（Stage 1 校準，約 3–4 runs @ 2 並發）**：約 25–35 分鐘
- **S4（Stage 2 主實驗，剩餘 ~41 runs @ 2 並發，單 run 約 12–15 分鐘）**：約 **4.5–5.5 小時**（建議 detached 放隔夜跑）
- **S5（彙整與畫圖）**：約 15–20 分鐘
