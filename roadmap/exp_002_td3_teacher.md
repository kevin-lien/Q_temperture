# exp_002（td3_25pct）：PegInsertionSide-v1 下的統一 SAC 黑盒 RL 老師比較

> 狀態：✅ 完成（2026-12-19 13:20，20/20 runs＋共用純 SAC 4/4）。結果：[`results/exp_002/td3_25pct/summary.md`](../results/exp_002/td3_25pct/summary.md)。2026-12-18 修改：老師目標由 ~20% 改為 **~25%**（與 BC 老師 `peg_bc25` 26.4% 強度對齊）；新增共用的純 SAC baseline。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過、smoke 過才跑正式、GPU 1 同時最多 3 個 ManiSkill run）。
> 原始 run 放 `runs/tmp2/exp_002_td3_25pct/`；成果放 `results/exp_002/td3_25pct/`；凍結老師放 `teachers/peginsertionside/peg_td3_25pct.pt`（附同名 `.json`）。
> 純 SAC baseline（不用老師，BC 老師版與 TD3 老師版共用）放 `runs/tmp2/exp_002_sac/main/`。
> （先前以 `EXP_002_TAG=TD3_teacher`、目標 20% 開始的老師訓練已於 1M 步、尚無候選時停止，不使用。）

---

## 1. 問題與假設

在 `exp_002`（[`roadmap/exp_002_peginsertionside.md`](exp_002_peginsertionside.md)）中，我們在稀疏獎勵 `PegInsertionSide-v1` 上使用 **BC 老師 `peg_bc25.pt`（26.4%）** 比較了 5 種統一 SAC 骨幹的黑盒老師方法，結果為 `jsrl` AUC 最高（0.664）、`soft_lqbc`（0.525）與 `e1`（0.496）次之且最終成功率三者打平（~0.95–0.96）、`lqbc` 3/4 啟動（0.271）、`tgrl` 0/4。

本子實驗（`exp_002/td3_25pct`）將老師換成 **稠密獎勵訓練的弱 RL（TD3）老師（~25% 獨立成功率）**，其餘環境、骨幹、組別、seeds 與步數完全鎖定與 `exp_002` 一致，檢驗：
1. 在高維關節控制（8 DoF、$H=100$）的稀疏 `PegInsertionSide-v1` 上，弱 RL 老師（~25%，與 BC 老師強度相近）下 5 種方法的相對排序是否與 BC 老師不同（特別是 `soft_lqbc` vs `jsrl`、`e1`、`lqbc`、`tgrl`）。
2. RL 老師（在較廣狀態分布上由 TD3 學出）是否能降低 `soft_lqbc` / `lqbc` 的冷啟動門檻，或改變 `jsrl` / `e1` 的前期探索優勢。

---

## 2. 階段一：訓練 ~25% 稠密獎勵 TD3 老師

| 項目 | 設定 |
|---|---|
| 腳本 | `experiments/maniskill_teacher.py` |
| 環境 | ManiSkill3 `PegInsertionSide-v1`，`normalized_dense` 獎勵，`pd_joint_delta_pos`（43 維 state、8 維 action），$H=100$，`ignore_terminations=True` |
| 演算法 | TD3：`Actor`（`256×256`）、LayerNorm `TwinCritic`（`256×256`）、$\gamma=0.95$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`buffer_size=1,000,000`、`expl_noise=0.15`、`random_eps=0.2`、`num_envs=256` |
| 步數與選點 | `max_steps=8,000,000`，每 50k 步評估 128 episodes；保留 128-ep 成功率落在 `[0.20, 0.32]` 的快照；達 `stop_after_success=0.36` 且已有候選即提早停止 |
| 驗證與輸出 | 取最接近 `0.25` 的前 3 個候選以 512 episodes（`eval_seed=90000`）重驗，選最接近 `0.25` 者存至 `teachers/peginsertionside/peg_td3_25pct.pt` 與 `teachers/peginsertionside/peg_td3_25pct.json` |
| 過關條件 | 512-ep 驗證 `eval/success_rate` 落在 `[0.20, 0.32]`；同時記錄 `success_once`，與 `peg_bc25`（26.4% end／27.5% once）並列 |

---

## 3. 階段二／三：正式實驗設定（與 `exp_002` 完全一致）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `PegInsertionSide-v1`，`sparse` 獎勵，`pd_joint_delta_pos`（43 維 state、8 維 action），$H=100$，`ignore_terminations=True` |
| 老師 | `teachers/peginsertionside/peg_td3_25pct.pt`（~25% 驗證成功率，確定性黑盒查詢、不加雜訊） |
| 離線資料（預載 demo） | **無**（zero-demo） |
| SAC 骨幹 | `TanhGaussianActor`（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm `TwinCritic`（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`policy_delay=1`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-8.0`）、`backup_entropy=False` |
| 步數與環境數 | `max_steps = 4,000,000`，`num_envs = 256` |
| Seeds | 4 seeds（`0, 1, 2, 3`） |
| 評估 | 每 50k 步評估 128 episodes（純學生確定性均值 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`） |
| 運算與紀錄 | 只用 GPU 1、CPU 綁 `taskset -c 0-9`、2 並發、detached、seed-major、W&B group `exp_002-peginsertionside-td3_25pct-4m`（純 SAC：`exp_002-peginsertionside-sac-4m`） |

---

## 4. 組別（5 組 × 4 seeds = 20 runs，另加共用的純 SAC 4 runs）

| 組別 | Worker | 老師執行 | 關鍵超參數 | 角色 | Runs |
|---|---|---|---|---|---|
| `soft_lqbc` | `experiments/exp6_sac_lqbc.py` | 0% | `T=0.3`, `lambda2=1.0` | 實驗組（Soft Q-filter BC，ours） | 4 |
| `lqbc` | `experiments/exp6_sac_lqbc.py` | 0% | `lambda2=1.0` | 實驗組（Hard Q-filter BC，ours） | 4 |
| `e1` | `experiments/exp_001_sac_baselines.py` | 自適應 | `p0=0.6`, `probe_every=5`, `ema_alpha=0.02` | 對照組（EMA 執行排程） | 4 |
| `jsrl` | `experiments/exp_001_sac_baselines.py` | 前綴遞減 | `max_horizon=100`, `horizon_step=10`, `window=20`, `tol=0.1` | 對照組（JSRL-Curriculum） | 4 |
| `tgrl` | `experiments/exp_001_sac_baselines.py` | 0%（雙 actor） | `coef_init=1.0`, `coef_step=0.01`, `coef_max=2.0` | 對照組（TGRL，ICML'23） | 4 |
| `sac` | `experiments/exp6_sac_lqbc.py`（`--arm sac`） | 不用老師 | 同 SAC 骨幹，`target_entropy=-8`（$=-\dim\mathcal{A}$） | 下限（純 online RL）；BC 老師版與 TD3 老師版共用 | 4 |

---

## 5. 判讀標準（事先定好，跑完不改）

設驗證後的 TD3 老師 512-ep 成功率為 $s_T$（目標 $\approx 0.25$）：
1. **超越老師**：某組 4 seeds 最終成功率（last-5 eval mean）$\ge s_T + 0.05$ 且至少 3/4 seeds $> s_T$，判定「成功超越老師」。
2. **兩兩勝負（同 seed 配對）**：若方法 A 在曲線平均（AUC）或最終成功率（last-5）上領先方法 B 至少 `+0.03` 且至少 3/4 seeds 同向勝出，判定 A 勝出；否則判定相當。
3. **穩定性**：比較各組 4 seeds 的成功啟動率（last-5 $\ge 0.5$）與樣本標準差 SD。
4. **RL 老師 vs. BC 老師對照**：對比本組與原 `exp_002`（`peg_bc25` 26.4%）各方法的 AUC、last-5 與啟動率變化；兩邊老師的 end／once 成功率差距寫進限制。
5. **贏過純 online RL**：某組 AUC 比 `sac` 高至少 `+0.03` 且至少 3/4 seeds 同向，判定樣本效率優於純 SAC。

符號：AUC $=\frac{1}{K}\sum_{k=1}^{K} \mathrm{SR}_k$（$\mathrm{SR}_k$ 為第 $k$ 次評估的 `eval/success_rate`，$K=80$）；last-5 $=\frac{1}{5}\sum_{k=K-4}^{K}\mathrm{SR}_k$。

---

## 6. 步驟表與預計時間

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S1 CPU 測試 | `bash scripts/run_exp_002.sh test` | 13/13 CPU 單元測試通過 |
| S2 訓練 TD3 老師 | `EXP_002_TAG=td3_25pct bash scripts/run_exp_002.sh teacher --target-success 0.25 --min-candidate-success 0.20 --max-candidate-success 0.32 --stop-after-success 0.36`（GPU 1，detached） | 產出 `teachers/peginsertionside/peg_td3_25pct.pt` 與 `.json`，512-ep SR $\in [0.20, 0.32]$ |
| S2b 純 SAC | `EXP_002_TAG=sac bash scripts/run_exp_002.sh smoke`，過了再 `EXP_002_TAG=sac bash scripts/run_exp_002.sh main`（1 組 × 4 seeds × 4M） | 4/4 完成、無 NaN |
| S3 Smoke | `EXP_002_TAG=td3_25pct bash scripts/run_exp_002.sh smoke`（5 組 × seed 0 × 100k 步） | 5/5 正常完成、無 NaN、維度（43/8、$H=100$）正確 |
| S4 正式實驗 | `EXP_002_TAG=td3_25pct bash scripts/run_exp_002.sh main`（20 runs × 4M 步，2 並發 detached，自動排隊不搶正在跑的 run） | 20/20 正常完成、無 NaN |
| S5 畫圖與報告 | `EXP_002_TAG=td3_25pct bash scripts/run_exp_002.sh plot`，撰寫 `results/exp_002/td3_25pct/summary.md` 並更新 `results/README.md` | 依 §5 判讀標準完成分析 |

- **預計時間**：
  - S2 TD3 老師訓練（早停於 36%）：~1,800 SPS，8M 步上限約 **75 分鐘**。
  - S2b 純 SAC 4 runs × 4M：與其他 run 共用 2-slot 池，約多 **5 小時**。
  - S3 Smoke（5 × 100k）：約 **5–8 分鐘**。
  - S4 正式 20 runs × 4M 步 @ 2 並發：約 **12–13 小時**（待 `exp_001` 釋放 slot 後自動銜接執行）。
