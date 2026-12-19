# exp_003：BC 權重 $\lambda_2$ 敏感度分析（Soft LQBC vs. 無 Q-filter 的 RL + BC）

> 狀態：📝 計畫草稿（2026-12-19），待確認後執行 Setting 1 Seed-0 Pilot。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過、smoke 過才跑正式）。
> 原始 run 放 `runs/tmp2/exp_003/`；成果放 `results/exp_003/`。

---

## 1. 問題與假設

### 研究問題
與不加 Q-filter 的固定權重 `RL + λ₂·BC`（`const_bc`，`w = 1.0`）相比，Soft Live Q-filter BC（`soft_lqbc`，`w = σ(ΔQ / T)`）對 BC 權重 $\lambda_2$ 的敏感度是否顯著更低？在不同老師依賴程度的兩個設定下，`const_bc` 的最佳 $\lambda_2^*$ 是否會偏移，而 `soft_lqbc` 維持寬廣的高表現高原？

### 假設
1. **高 $\lambda_2$ 區間（`3.0, 10.0, 30.0`）**：`const_bc` 因無 Q-filter，會持續將學生拉回 13.9% 的弱老師動作，導致最終成功率與 AUC 明顯下滑；`soft_lqbc` 因學生超越老師後 $\sigma(\Delta Q / T) \to 0$（實測後期約 `0.08`），高 $\lambda_2$ 仍能維持高成功率。
2. **低 $\lambda_2$ 區間（`0.1, 0.3`）**：若老師訊號太弱，低 $\lambda_2$ 可能啟動緩慢或失敗；`soft_lqbc` 與 `const_bc` 在此區間的表現差異反映啟動門檻。
3. **跨設定遷移（待選定 Setting 2 後驗證）**：`const_bc` 在一個設定表現最好的 $\lambda_2^*$，換到另一個老師依賴度不同的設定時表現下降；`soft_lqbc` 在兩個設定上對 $\lambda_2$ 的高原重疊區寬廣。

---

## 2. 實驗設定

### Setting 1（已定案）：`StackCube-v1` + `18pctRL` 老師

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（48 維 state、4 維 action），$H=50$，`ignore_terminations=True` |
| 老師 | `teachers/stackcube_18pct.pt`（RL 老師，512-ep 驗證 `13.9%` end / `47.3%` once，確定性黑盒查詢） |
| 離線資料（預載 demo） | **無**（zero-demo） |
| SAC 骨幹（與 `exp6` / `exp_001` 一致） | `TanhGaussianActor`（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm `TwinCritic`（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`policy_delay=1`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-4.0`）、`backup_entropy=False` |
| 步數與環境數 | `max_steps = 3,000,000`，`num_envs = 256` |
| 評估 | 每 50k 步評估 128 episodes（純學生確定性均值 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`） |
| 運算與紀錄 | 只用 GPU 1、CPU 綁 `taskset -c 0-9`、2 並發、detached、W&B group `exp_003-lambda-sweep-18pctRL` |

### Setting 2（待定）：於 Setting 1 Pilot 結果出來後擇一

- **候選 A**：`PegInsertionSide-v1`（`peg_bc25` 或 `peg_td3_25pct`，不同任務、$H=100$、不同 Q 值尺度與探索難度）
- **候選 B**：`StackCube-v1` + `n50`（6.6% 弱 BC 老師，同環境但啟動門檻高得多）

---

## 3. 組別與 $\lambda_2$ 網格

對數間距 6 點網格：**$\lambda_2 \in \{0.1,\ 0.3,\ 1.0,\ 3.0,\ 10.0,\ 30.0\}$**（跨度 300×）。

Actor loss：
$$\mathcal{L}_{\text{actor}} = \mathbb{E}[\alpha \log \pi(a|s) - Q(s, a)] + \lambda_2 \cdot \mathbb{E}\big[w(s)\,\|\mu_\pi(s) - a^T\|_2^2\big]$$

| 方法 | 角色 | Worker 與參數 | $w(s)$ |
|---|---|---|---|
| `soft_lqbc` | 實驗組（ours） | `experiments/exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 <λ>` | $\sigma(\Delta Q(s) / 0.3)$ |
| `const_bc` | 對照組（無 Q-filter） | `experiments/exp6_sac_lqbc.py --arm const_bc --bc-const-weight 1.0 --lambda2 <λ>` | $1.0$（固定常數） |

> **重用既有資料**：`soft_lqbc` 在 $\lambda_2 = 1.0$ 的 4 seeds 已於 `exp_001` (`runs/tmp2/exp_001_18pctRL/main/soft_lqbc_18pctRL_s{0..3}`) 完成（AUC `0.767 ± 0.017`，last-5 `0.932 ± 0.034`），直接沿用不重跑。

### Phase 1（Seed-0 Pilot，11 個新 run）

| 順序 | Run（2 並發配對） | 目的 |
|---|---|---|
| 1 | `const_bc λ=10.0 s0` + `soft_lqbc λ=10.0 s0` | 優先觀察高 $\lambda_2$ 是否開始傷害 `const_bc` |
| 2 | `const_bc λ=30.0 s0` + `soft_lqbc λ=30.0 s0` | 確認極高 $\lambda_2$ 的崩潰與保護效果 |
| 3 | `const_bc λ=0.1 s0` + `soft_lqbc λ=0.1 s0` | 確認極低 $\lambda_2$ 的啟動下限 |
| 4 | `const_bc λ=3.0 s0` + `soft_lqbc λ=3.0 s0` | 補齊中高 $\lambda_2$ 轉折點 |
| 5 | `const_bc λ=0.3 s0` + `soft_lqbc λ=0.3 s0` | 補齊中低 $\lambda_2$ 轉折點 |
| 6 | `const_bc λ=1.0 s0` | 對應既有 `soft_lqbc λ=1.0 s0`（exp_001） |

---

## 4. 判讀標準（事先定好，跑完不改）

1. **高原寬度（單設定敏感度）**：定義「高表現點」為最終成功率 last-5 $\ge 0.85$。比較兩個方法在 6 個 $\lambda_2$ 點中達成高表現的點數（與涵蓋的倍數範圍）：
   - 若 `soft_lqbc` 的高表現點數 $\ge$ `const_bc` 至少 2 個點（且在 $\lambda_2 \ge 3.0$ 維持高表現而 `const_bc` 掉出高表現），判定 **`soft_lqbc` 對 $\lambda_2$ 顯著更不敏感**。
2. **表現落差（最差點與方差）**：比較 6 個 $\lambda_2$ 點上的 AUC 範圍（$\max - \min$）與跨 $\lambda_2$ 標準差；預期 `soft_lqbc` 顯著小於 `const_bc`。
3. **Pilot 調整條件（進 Phase 2 前）**：
   - 若 `const_bc` 在 $\lambda_2 = 30.0$ 仍未明顯下滑（last-5 $> 0.85$），Phase 2 向上延伸網格（例如加 `100.0`）。
   - 若兩者在 $\lambda_2 = 0.1$ 皆未下滑，可維持 `0.1` 為下界或改在 Setting 2 觀察低 $\lambda_2$ 失效。
4. **跨設定遷移（Phase 2，選定 Setting 2 後）**：取 `const_bc` 在 Setting 1 表現最佳的 $\lambda_2^*$ 套用到 Setting 2（反之亦然），檢查是否出現明顯退化（AUC 或 last-5 掉 $\ge 0.10$），同時檢驗 `soft_lqbc` 是否存在同一組 $\lambda_2$ 在兩設定皆達高表現。

---

## 5. 步驟表與預計時間

| 步驟 | 內容 | 過關條件 | 預計時間 |
|---|---|---|---|
| S1 準備腳本與測試 | 新增 `scripts/run_exp_003.sh`、`experiments/exp_003_plot.py`，跑 CPU 單元測試（GPU 隱藏） | 測試全部通過、`--arm const_bc --bc-const-weight 1.0` 驗證無誤 | 5 分鐘 |
| S2 Smoke 測試 | `const_bc` 與 `soft_lqbc` 各 1 run（seed 0、$\lambda_2=10.0$、100k 步，GPU 1） | 2/2 完成、無 NaN、確認 `const_bc` 的 `bc/batch_soft_weight_mean` 與 loss 正常 | ~3 分鐘 |
| S3 Phase 1 Pilot | Setting 1 Seed-0 11 runs（3M 步、2 並發 detached、GPU 1） | 11/11 完成、無 NaN | **~4.5 小時**（5.5 對 × ~48 分鐘） |
| S4 Pilot 繪圖與檢討 | 產出 `results/exp_003/pilot/` 的 `AUC / last-5 vs. log(λ₂)` 圖表 | 依 §4 檢視網格範圍並敲定 Setting 2 與 Phase 2 seeds 數 | 5 分鐘 |
| S5 Phase 2 正式（待定） | Setting 1 補齊多 seeds + Setting 2 多 seeds | 產出雙面板最終圖與 `results/exp_003/summary.md` | 視 Setting 2 與 seeds 數而定 |

---

## 6. 呈現方式（最終圖設計）

- **主圖（`fig_exp_003_lambda_sweep.png`）**：橫軸為 $\log_{10}(\lambda_2)$，縱軸分別為 **Last-5 Success Rate** 與 **AUC**（Phase 2 含 mean ± SD 誤差帶），兩條線對比 `Soft LQBC (T=0.3)` vs. `RL + BC (no Q-filter)`，並畫出老師基準線（13.9%）。Setting 2 完成後以左右雙面板呈現兩個設定。
- **附圖（`fig_exp_003_curves.png`）**：每個 $\lambda_2$ 一小格的學習曲線（eval SR vs. steps），方便直接檢視「啟動失敗」與「後期被弱老師拉低」兩種不同的失效模式。
