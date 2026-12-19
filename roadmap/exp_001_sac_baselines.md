# exp_001：統一 SAC 骨幹下的黑盒弱老師方法比較（Hard/Soft LQBC vs. E1 / JSRL / TGRL）

> 狀態：✅ 完成（2026-12-18 05:32，3080 Ti server GPU 1，e1 / jsrl / tgrl 共 12 runs）。結果：`results/exp_001/summary.md`。
> 換老師（例如 n50）：`EXP_001_TEACHER_TAG=n50 EXP_001_ARMS="jsrl" bash scripts/run_exp_001.sh smoke|main|status|plot`，run 放 `runs/tmp2/exp_001_n50/`，成果放 `results/exp_001/n50/`。
> **不用重跑** `sac`、`lqbc`、`soft_lqbc`：三組來自 `exp6` 的 `n75`（4 seeds）已打包為輕量錨點資料放於 `results/exp_001/exp6_anchors/`，畫圖腳本會自動合併所有 6 組。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過、smoke 過才跑正式）。

---

## 1. 研究問題與比較目標

在與 `exp6` 完全相同的設定（**SAC 骨幹、零預載 demo、稀疏獎勵 `StackCube-v1`、弱黑盒 BC 老師 `n75` 15.0%**）下，比較我們的方法（`soft_lqbc`、`lqbc`）與三個代表性黑盒老師線上 RL 基線：
- **`e1`**：EMA 自適應老師執行排程（$p_r = 0.6 \cdot (1 - \text{EMA}_r)$，probe 比例 1/5）
- **`jsrl`**：Jump-Start RL（Curriculum prefix schedule，由 $H=50$ 每次縮減 5 步）
- **`tgrl`**：Teacher-Guided RL（Shenfeld et al., ICML 2023；雙 actor + $Q^{\text{BC}}$ + 全域自適應權重 $\beta$，已修正 CleanRL repo 的 `qf_kl` target bug 與稀疏獎勵零回報提早歸零問題）

---

## 2. 實驗設定（全部鎖定與 `exp6` 相同）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（48 維 state、4 維 action），$H=50$，`ignore_terminations=True` |
| 老師 | `teachers/exp5_demo_count/stackcube_n75.pt`（15.0% end / 19.7% once，確定性黑盒查詢、不加雜訊） |
| 離線資料（預載 demo） | **無**（zero-demo） |
| SAC 骨幹（與 `exp6` 完全一致） | `TanhGaussianActor`（`256×256`，`log_std_init=-2.0`，`log_std_max=-1.6`）、twin LayerNorm `TwinCritic`（`256×256`）、$\gamma=0.99$、$\tau=0.005$、`lr=3e-4`、`utd=0.125`、`batch_size=256`、`policy_delay=1`、自動 $\alpha$（`initial_alpha=0.05`，`target_entropy=-4.0`）、`backup_entropy=False` |
| 步數與環境數 | `max_steps = 3,000,000`，`num_envs = 256` |
| Seeds | 4 seeds（`0, 1, 2, 3`） |
| 評估 | 每 50k 步評估 128 episodes（純學生確定性均值 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`） |
| 原始 run 路徑 | `runs/tmp2/exp_001/main/<arm>_n75_s<seed>/` |
| 成果輸出路徑 | `results/exp_001/`（`fig_exp_001.png`、`results.md`、`results.json`、`summary.md`） |

---

## 3. 組別總表（6 組 × 4 seeds = 24 runs；本實驗只需新跑 12 runs）

| 組別 | 類別 | 老師執行 | 來源 | 需執行？ |
|---|---|---|---|---|
| `soft_lqbc`（$T=0.3, \lambda_2=1.0$） | Per-state Soft Q-filter BC（ours） | 0% | `results/exp_001/exp6_anchors/` | ❌ 已有（AUC `0.689 ± 0.048`，last-5 `0.930 ± 0.016`，4/4） |
| `lqbc`（$\lambda_2=1.0$） | Per-state Hard Q-filter BC（ours） | 0% | `results/exp_001/exp6_anchors/` | ❌ 已有（AUC `0.406 ± 0.286`，last-5 `0.682 ± 0.455`，3/4） |
| `sac` | 無老師下限 | 0% | `results/exp_001/exp6_anchors/` | ❌ 已有（AUC `0.000 ± 0.000`，last-5 `0.000 ± 0.000`，0/4） |
| `e1` | EMA 老師執行排程 | 自適應（$p_0=0.6$） | `runs/tmp2/exp_001/main/` | ✅ **跑 4 seeds** |
| `jsrl` | JSRL-Curriculum 前綴執行 | 前綴遞減（$50 \to 0$） | `runs/tmp2/exp_001/main/` | ✅ **跑 4 seeds** |
| `tgrl` | TGRL 全域自適應 BC 權重 | 0%（128/128 雙 actor rollout） | `runs/tmp2/exp_001/main/` | ✅ **跑 4 seeds** |

---

## 4. 隊友 / Agent 執行手冊（Step-by-Step）

> 相關檔案皆已寫好並通過 CPU 單元測試：
> - Worker：`experiments/exp_001_sac_baselines.py`
> - CPU 測試：`experiments/test_exp_001_sac_baselines.py`
> - 排程腳本：`scripts/run_exp_001.sh`
> - 合併畫圖與彙整：`experiments/exp_001_plot.py`
> - `exp6` 錨點資料：`results/exp_001/exp6_anchors/`

### Step 1：確認環境與跑 CPU 測試（GPU 藏起來）
確認 `.env` 已設定 `SPRED_GPU_UUID`（必須是 GPU 1）與 `MANISKILL_PYTHON`，然後跑單元測試：
```bash
bash scripts/run_exp_001.sh test -v
```
**過關條件**：13/13 tests passed（涵蓋 `exp_001` 與 `exp6`）。

### Step 2：Smoke 測試（GPU 1，100k 步，seed 0，約 3–4 分鐘）
```bash
bash scripts/run_exp_001.sh smoke
```
**過關條件**：終端印出 `Smoke check PASSED.`，`e1`、`jsrl`、`tgrl` 三組皆正常完成、無 NaN、且 `eval/success_rate`、`exec/teacher_fraction`、`sac/*` 指標皆有值。

### Step 3：啟動正式 12 runs（detached、2 並發、seed-major、只用 GPU 1）
```bash
bash scripts/run_exp_001.sh main
```
- 排程器以 `setsid nohup taskset -c 0-9` 在背景執行（關掉 SSH 不會中斷）。
- 預估時間：12 runs @ 2 並發（每對約 45–55 分鐘，其中 `tgrl` 因雙 actor + 雙 critic 約 60 分鐘）≈ **5–6 小時**。
- 查看進度：
  ```bash
  bash scripts/run_exp_001.sh status
  tail -f runs/tmp2/exp_001/status
  ```
- 確認只用 GPU 1：`nvidia-smi` 確認 GPU 0 無自己的行程。
- 若中途需查看尚未完成的圖：
  ```bash
  bash scripts/run_exp_001.sh plot --partial
  ```

### Step 4：跑完後產出最終圖表與報告（CPU）
當 `runs/tmp2/exp_001/status` 出現 `EXP_001 COMPLETE (12/12 new runs).` 後：
```bash
bash scripts/run_exp_001.sh plot
```
此指令會自動合併 `results/exp_001/exp6_anchors/`（`soft_lqbc`、`lqbc`、`sac`）與 `runs/tmp2/exp_001/main/`（`e1`、`jsrl`、`tgrl`），輸出：
- `results/exp_001/fig_exp_001.png`（左：6 組學生獨立評估成功率 mean ± SD；右：訓練時老師執行比例）
- `results/exp_001/results.md`、`results/exp_001/results.json`

接著依 `AGENTS.md` §4–§5 撰寫 `results/exp_001/summary.md`、更新 `results/README.md`，並依 §6 流程 commit & push 到 `dev`。

---

## 5. 判讀標準（事先定好，跑完不改）

1. **對比執行類基線（`e1`、`jsrl`）**：在 4 seeds 的曲線平均（AUC）與最終成功率（last-5）上，比較 0% 老師執行的 `soft_lqbc` 是否能打平或勝過需要老師執行動作的 `e1` 與 `jsrl`（差值 ≥ `0.03` 且 ≥ 3/4 seeds 同向領先判定勝出）。
2. **對比全域自適應 BC 基線（`tgrl`）**：在同為 0% 老師執行的條件下，比較 per-state Soft Q-filter（`soft_lqbc`）與全域權重調整（`tgrl`）的 AUC、last-5 與成功啟動率（last-5 ≥ `0.5` 的 seed 數）。
3. **穩定性**：統計各組 4 seeds 的啟動成功率（last-5 ≥ `0.5`）與 SD。

---

## 6. lab-1011 執行計畫（Kevin，2026-12-18）

- **我們的方法**：`soft_lqbc`（per-state soft Q-filter BC，exp6 新版）、`lqbc`（hard Q-filter BC）、`e1`（EMA 老師執行排程；本 roadmap §3 把它列在基線欄，但在 EXP_B 系列它是 ours）。
- **今晚要跑**：`e1`、`jsrl`、`tgrl` × seeds 0–3 = 12 runs × 3M 步，老師 `n75`（15.0%）。`soft_lqbc`、`lqbc`、`sac` 用 exp6 的 n75 結果（`results/exp_001/exp6_anchors/`），不重跑。
- **環境檢查**：2026-12-18 00:40 在 lab-1011 跑 `bash scripts/run_exp_001.sh test` → 13/13 passed（`.env` 的 `SPRED_GPU_UUID` = GPU 1、`MANISKILL_PYTHON` 已設定）。GPU 1 目前空著（EXP_B8 已完成，B3–B7 暫停）。
- **步驟**：`smoke`（100K 步，e1 + jsrl 並行，再 tgrl，約 5 分鐘）→ 看 `Smoke check PASSED.` → `main`（detached，seed-major）。
- **並發數**：腳本預設 2 個；GPU 1 現在沒有別的實驗，可用 `EXP_001_MAX_CONCURRENT=3 bash scripts/run_exp_001.sh main`（3 個，約 4 小時，2 個約 5–6 小時）。
- **注意**：`busy_slots` 只數 exp_001 自己的 run；若之後 B 系列恢復，兩邊合計不能超過 3 個。開跑時把 exp_001 加進 `experiments/running_status.py`（CLAUDE.md §4）。
- **和 EXP_B8 不可直接比**：EXP_B8 是 IBRL 型老師 + demo 放進 replay、我寫的 SAC（α 起始 1、log σ ≤ 2、lr 1e-4、UTD 0.5、n-step 1、2M）；exp6 / exp_001 是零 demo、exp6 的 SAC（α 起始 0.05、log σ ≤ −1.6、lr 3e-4、UTD 0.125、3M）。
