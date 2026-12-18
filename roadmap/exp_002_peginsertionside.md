# exp_002：PegInsertionSide-v1 下的統一 SAC 黑盒老師比較（Hard/Soft LQBC vs. E1 / JSRL / TGRL）

> 狀態：📝 計畫已寫好（2026-12-17），準備 smoke 與正式執行。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過、smoke 過才跑正式）。
> 原始 run 放 `runs/tmp2/exp_002/main/`；成果放 `results/exp_002/`。

---

## 1. 問題與假設

在更高難度、更高動作維度（8 維關節控制、$H=100$）的稀疏獎勵 `PegInsertionSide-v1` 上，以零預載 demo 與黑盒 BC 老師 `peg_bc25.pt`（26.4% end / 27.5% once），使用與 `exp6` / `exp_001` 完全一致的 **SAC 骨幹與超參數**，比較 5 種黑盒老師線上 RL 方法：
- `soft_lqbc`（$T=0.3, \lambda_2=1.0$）、`lqbc`（$\lambda_2=1.0$）
- `e1`（EMA 老師執行排程）
- `jsrl`（JSRL-Curriculum 前綴執行排程）
- `tgrl`（TGRL 全域自適應 BC 權重）

---

## 2. 實驗設定（與 `exp_001` / `exp6` 鎖定一致）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `PegInsertionSide-v1`，`sparse` 獎勵，`pd_joint_delta_pos`（43 維 state、8 維 action），$H=100$，`ignore_terminations=True` |
| 老師 | `teachers/peginsertionside/peg_bc25.pt`（26.4% end / 27.5% once，確定性黑盒查詢、不加雜訊） |
| 離線資料（預載 demo） | **無**（zero-demo） |
| SAC 骨幹 | `TanhGaussianActor`（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm `TwinCritic`（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`policy_delay=1`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-8.0`）、`backup_entropy=False` |
| 步數與環境數 | `max_steps = 4,000,000`，`num_envs = 256` |
| Seeds | 4 seeds（`0, 1, 2, 3`） |
| 評估 | 每 50k 步評估 128 episodes（純學生確定性均值 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`） |
| 運算與紀錄 | 只用 GPU 1、CPU 綁 `taskset -c 0-9`、2 並發、detached、seed-major、W&B group `exp_002-peginsertionside-bc25-5m` |

---

## 3. 組別（5 組 × 4 seeds = 20 runs）

| 組別 | Worker | 老師執行 | 關鍵超參數 | Runs |
|---|---|---|---|---|
| `soft_lqbc` | `experiments/exp6_sac_lqbc.py` | 0% | `T=0.3`, `lambda2=1.0` | 4 |
| `lqbc` | `experiments/exp6_sac_lqbc.py` | 0% | `lambda2=1.0` | 4 |
| `e1` | `experiments/exp_001_sac_baselines.py` | 自適應 | `p0=0.6`, `probe_every=5`, `ema_alpha=0.02` | 4 |
| `jsrl` | `experiments/exp_001_sac_baselines.py` | 前綴遞減 | `max_horizon=100`, `horizon_step=10`, `window=20`, `tol=0.1` | 4 |
| `tgrl` | `experiments/exp_001_sac_baselines.py` | 0%（128/128 雙 actor） | `coef_init=1.0`, `coef_step=0.01`, `coef_max=2.0` | 4 |

---

## 4. 判讀標準（事先定好，跑完不改）

1. **超越老師**：某組 4 seeds 最終成功率（last-5 eval mean）高於老師基準 `0.264` 至少 `+0.05`（≥ `0.314`）且至少 3/4 seeds 超過老師，判定「成功超越老師」。
2. **兩兩勝負（同 seed 配對）**：若方法 A 在曲線平均（AUC）或最終成功率（last-5）上領先方法 B 至少 `+0.03` 且至少 3/4 seeds 同向勝出，判定 A 勝出，否則判定兩者相當。
3. **穩定性**：比較各組 4 seeds 的成功啟動率（last-5 ≥ `0.5`）與樣本標準差 SD。

---

## 5. 步驟表與預計時間

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S1 CPU 測試 | `bash scripts/run_exp_002.sh test` | 13/13 CPU 單元測試通過 |
| S2 Smoke | `bash scripts/run_exp_002.sh smoke`（5 組 × seed 0 × 100k 步） | 5/5 正常完成、無 NaN、老師與環境維度（43/8、$H=100$）正確 |
| S3 正式實驗 | `bash scripts/run_exp_002.sh main`（20 runs × 4M 步，2 並發 detached on GPU 1） | 20/20 正常完成、無 NaN |
| S4 畫圖與報告 | `bash scripts/run_exp_002.sh plot`，撰寫 `results/exp_002/summary.md` 並更新 `results/README.md` | 依 §4 判讀標準完成分析 |

- **預計時間**：20 runs × 4M 步 @ 2 並發（每對約 80 分鐘）≈ **12–13 小時**（detached 隔夜執行）。
