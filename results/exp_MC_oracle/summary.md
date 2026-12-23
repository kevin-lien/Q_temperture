# exp_MC_oracle：Soft Q-BC 的 Critic 能否分辨好壞老師動作？（Monte Carlo Oracle 拆解）

> 狀態：✅ 完成（2026-12-22 23:22，2 seeds × 4 checkpoints = 8 次完整評估，共 4,096 個探測狀態）。計畫：`roadmap/exp_MC_oracle.md`。
> 重畫：`bash scripts/run_exp_mc_oracle.sh plot`

![exp_MC_oracle](fig_exp_MC_oracle_summary.png)

## 問題
在 `exp6` 的 `n200`（48.8% BC 老師）上，Soft Q-BC 的 hard accept rate $\Pr[\Delta Q_\theta > 0]$ 在 `0.25M` 步（學生尚弱於老師時）就已驟降至 `~0.10–0.15`。本實驗透過從完全相同物理狀態分岔的 **Twin-Branch Monte Carlo Oracle**，直接檢驗 critic $Q_\theta$ 的 $\Delta Q_\theta(s) = \min Q_\theta(s, a^T) - \min Q_\theta(s, \mu_\pi)$ 到底能不能分辨「這個狀態下老師動作是否真的比學生動作好」。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`，$H=50$，`ignore_terminations=True` |
| 老師 | `teachers/exp5_demo_count/stackcube_n200.pt`（48.8% end，確定性黑盒查詢） |
| 學習器 | Soft Q-BC（`exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0`），2 seeds（`0, 1`）× 2M 步 |
| Checkpoints | `0.25M`、`0.50M`、`1.00M`、`2.00M`（每個 checkpoint 同時存 actor + critic） |
| 探測狀態 | 每 checkpoint 從 on-policy rollout 分層採樣 $N=512$ 個狀態（16 個時間步 $t \in [0, 44]$ × 各 32 個狀態） |
| Oracle 分岔 | `set_state_dict` 精確還原物理狀態（誤差 `2.1e-6`）；主評估 `k=1` CRN（$M=16$ 配對隨機 rollout，$\gamma=0.99$），輔以 `k=5` CRN 與 `k=1` 確定性 rollout |
| 關鍵狀態定義 | $|\Delta Q^\pi_{\text{MC}}(s)| \ge 0.5$（選錯動作會實質影響折扣回報的狀態） |

## 組別

| 協定 | 分岔步數 $k$ | 後續 rollout | 角色 |
|---|---|---|---|
| `k1_crn` | $k=1$ | 隨機學生 $\pi$，CRN $M=16$ | 主評估（嚴格對應 $Q^\pi(s, a)$ 定義） |
| `k5_crn` | $k=5$ | 隨機學生 $\pi$，CRN $M=16$ | 高訊雜比輔助檢驗 |
| `k1_det` | $k=1$ | 確定性學生 $\mu_\pi$，$M=1$ | 確定性評估對照 |

## 結果

### 主評估：`k=1` CRN（`n=2` seeds，mean ± SD；詳細見 [results.md](results.md)）

| Step | Eval SR | Decisive % | AUROC | Spearman $\rho$ | Partial $\rho(\Delta Q, \Delta\text{MC} \mid d_a)$ | Hard Prec | Hard Rec | Mean $\Delta Q_\theta$ (all) | Mean $\Delta\text{MC}$ (all) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.25M` | `0.012 ± 0.017` | `0.006 ± 0.008` | `0.333` (`n=1`) | `-0.143` | `0.309` | — | `0.000` | `-0.465 ± 0.153` | `+0.003 ± 0.004` |
| `0.50M` | `0.262 ± 0.149` | `0.386 ± 0.012` | `0.593 ± 0.098` | `0.113 ± 0.110` | `0.110 ± 0.112` | `0.651 ± 0.161` | `0.263 ± 0.084` | `-2.683 ± 0.165` | `+0.262 ± 0.127` |
| `1.00M` | `0.766 ± 0.011` | `0.384 ± 0.007` | `0.563 ± 0.013` | `0.101 ± 0.125` | `0.138 ± 0.084` | `0.642 ± 0.093` | `0.217 ± 0.080` | `-1.830 ± 0.107` | `+0.285 ± 0.086` |
| `2.00M` | `0.871 ± 0.083` | `0.433 ± 0.001` | `0.636 ± 0.072` | `0.278 ± 0.194` | `0.090 ± 0.058` | `0.550 ± 0.071` | `0.284 ± 0.019` | `-2.535 ± 0.254` | `-0.473 ± 0.382` |

### OOD 動作距離混淆（$d_a = \|a^T - \mu_\pi\|_2$，`k=1` CRN 關鍵狀態）

| Checkpoint | `s0` $\rho(\Delta Q_\theta, d_a)$ | `s0` 原始 $\rho(\Delta Q_\theta, \Delta\text{MC})$ → 偏相關 | `s1` $\rho(\Delta Q_\theta, d_a)$ | `s1` 原始 $\rho(\Delta Q_\theta, \Delta\text{MC})$ → 偏相關 |
|---|---:|---|---:|---|
| `0.50M` | `-0.576` | `+0.035 → +0.031` | `-0.574` | `+0.191 → +0.189` |
| `1.00M` | `-0.417` | `+0.190 → +0.198` | `-0.544` | `+0.013 → +0.079` |
| `2.00M` | **`-0.798`** | **`+0.415 → +0.131`** | **`-0.578`** | **`+0.140 → +0.050`** |

## 判讀（依 `roadmap/exp_MC_oracle.md` §4 事先定好標準）

1. **H1（有效判別：AUROC $\ge 0.65$、$\rho \ge 0.25$ 且控制 $d_a$ 後偏相關 $\ge 0.15$）**：**不成立**。`0.50M`、`1.00M`、`2.00M` 三個主要 checkpoint 均未同時達標（`k=1` CRN AUROC 分別為 `0.593`、`0.563`、`0.636`，偏相關分別為 `0.110`、`0.138`、`0.090`）。
2. **H2（受 OOD 負偏差與動作距離主導、實質判別力極弱）**：**成立**。
   - **嚴重負偏差**：`0.50M` 與 `1.00M` 時老師在關鍵狀態上實際仍略優於學生（真實勝率 `58%` / `57%`，平均 $\Delta\text{MC} = +0.26$ / $+0.29$），但 critic 給出強烈負值（$\Delta Q_\theta = -2.68$ / $-1.83$），把約 80% 狀態拒掉，Hard-gate Precision（`0.65` / `0.64`）僅比隨機基準（`0.58` / `0.57`）高約 7 個百分點，Recall 僅 `0.22–0.26`。
   - **OOD 動作距離主導**：在所有 checkpoint，$\Delta Q_\theta$ 與動作距離 $d_a = \|a^T - \mu_\pi\|_2$ 都有強烈負相關（$\rho = -0.42$ 至 $-0.80$）。`2.00M` 表面上較高的原始相關（`s0` `0.415`）主要來自「收斂後的學生接近最佳，任何偏離 $\mu_\pi$ 越遠的動作越差」（`s0` $\rho(\Delta\text{MC}, d_a) = -0.431$）；一旦控制 $d_a$，偏相關驟降至 `0.090 ± 0.058`。
   - **Quintile Lift（Panel C）**：在學習最關鍵的 `0.50M` 與 `1.00M`，五個 $\Delta Q_\theta$ 分位數的真實平均 $\Delta\text{MC}$ 幾乎是**平的**。
3. **H3（階段演進）**：部分觀察到 `2.00M` 原始 AUROC 略升（`0.636`，`k=5` `0.704`），但幾乎完全可由 OOD 動作距離解釋，而非 critic 真正學會評估未見過的老師動作價值。

## 結論
在 zero-demo、0% 老師執行的設定下，Soft Q-BC 的 critic **並不能可靠地以 per-state 方式分辨好壞老師動作**：$\Delta Q_\theta$ 主要反映「對 OOD 老師動作的距離懲罰」與「隨 $Q$ 尺度放大的系統性負偏差」。這與 `exp6`（`n200` 早期 accept rate 驟降）及 `exp_003` / `const_bc_n50` 的結果完全一致——Soft Q-BC 的優勢主要來自 **Q-scale 自動退火效應**（早期 $Q \approx 0 \Rightarrow w \approx 0.5$ 穩定啟動；後期 $|Q|$ 變大 $\Rightarrow w \to 0.1$ 避免拖累），而非精準的逐狀態動作篩選。

## 限制
- 僅測 2 seeds（`0, 1`）與單一任務／老師（`StackCube-v1` `n200`）；`0.25M` 因學生成功率極低（`0.012`），僅極少數狀態達關鍵門檻 $|\Delta\text{MC}| \ge 0.5$（`s1` 為 0 個）。
- 推測：若要讓 critic 真正獲得對老師動作的判別力，可能需要將少量老師動作或老師軌跡放入 critic 訓練資料（減緩 OOD 負偏差），待後續實驗驗證。

原始資料：`runs/tmp2/exp_MC_oracle/`（`train/` 含 8 個 full checkpoints，`eval/` 含 8 個 Oracle JSON）。
