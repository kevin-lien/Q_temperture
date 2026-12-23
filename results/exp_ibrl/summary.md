# exp_ibrl：IBRL soft（SAC 骨幹）放進投影片第 19 頁的 Results 表

> 狀態：✅ 完成（2026-12-23 07:25，18/18 runs，RunPod A100 SXM 80GB，約 8.7 小時）。計畫：`roadmap/exp_ibrl.md`。
> 重算：`python experiments/exp_ibrl_results.py`（CPU，讀 `results/exp_ibrl/run_data/`，可用 `--runs` 改指 `runs/tmp2/exp_ibrl/`；`--wandb` 另推一個 figure run）。
> W&B：project `exp_ibrl_soft`（entity Brasil_volleyball），每個 run 名 `ibrl_soft_<老師>_s<seed>`。

![table](fig_exp_ibrl_table.png)

## 問題

表格的四欄（RL + const BC、Soft Q-filter、JSRL、SAC）都在同一個 SAC 骨幹上跑；IBRL soft 先前只有 TD3 版（`maniskill_compare.py` 的 `ibrl_soft`）。
把 IBRL soft 做進同一個 SAC worker，用表格原本的六個設定（同老師、同環境旗標、同評估排程、seeds 0–2）跑一遍，看它排在哪裡。

## 方法：IBRL soft（SAC）

- 骨幹：exp6 的 SAC（`SACLQBCAgent` arm `sac`），零 demo，沒有 BC 項。
- 執行：每一步以機率 σ((Q(s,a_T) − Q(s,a_L)) / 0.2) 執行老師動作（`ActionSelector(mode="soft")`，與 TD3 版相同）。
- TD target（新增，`boot_rule="soft"`）：在 s′ 也讓 target critic 評老師動作，依同樣的 soft 規則決定 bootstrap 用 Q′(s′,a_T) 還是 Q′(s′,a_L)；target 沒有熵項，所以是純 Q 比較。
- 評估：學生單獨的確定性策略（與表格一致）。AUC = 所有 eval 的平均，last-5 = 最後 5 次平均。

## 設定

| 表格列 | 老師（pod 上重新驗證） | 環境旗標 | 步數 |
|---|---|---|---|
| StackCube RL 15% | `teachers/stackcube_18pct.pt`（0.129） | StackCube-v1, pd_ee_delta_pos, sparse, 256 envs | 3M |
| StackCube BC 12% | `teachers/exp5_demo_count/stackcube_n75.pt`（0.119） | 同上 | 3M |
| PegInsertion RL 19% | `teachers/peginsertionside/peg_td3_25pct.pt`（0.180） | PegInsertionSide-v1, pd_joint_delta_pos, sparse | 4M |
| PegInsertion BC 26% | `teachers/peginsertionside/peg_bc25.pt`（0.242） | 同上 | 4M |
| AntMaze RL 23% | `teachers/maze/antmaze-umaze_td3_19pct.pt`（0.230） | maze/antmaze-umaze, 32 envs, eval 32×64, UTD 0.5 | 2M |
| AntMaze BC 19% | `teachers/maze/antmaze-umaze_n100.pt`（0.148，128 局） | 同上 | 2M |

環境：mani_skill 3.0.0b21、sapien 3.0.3、gymnasium-robotics 1.2.4、mujoco 2.3.7、torch 2.16；4 個 run 同時跑，每個約 400–500 steps/s。

## 結果（AUC，3 seeds 平均 ± SD）

| 設定 | RL + const BC | Soft Q-filter | JSRL | SAC | **IBRL soft** | IBRL soft 各 seed |
|---|---|---|---|---|---|---|
| StackCube RL 15% | 0.755 | 0.768 | 0.665 | 0.000 | 0.293 ± 0.231 | 0.312, 0.000, 0.565 |
| StackCube BC 12% | 0.672 | 0.695 | 0.756 | 0.000 | 0.000 ± 0.000 | 0, 0, 0 |
| PegInsertion RL 19% | 0.700 | 0.651 | 0.586 | 0.000 | 0.633 ± 0.018 | 0.612, 0.630, 0.656 |
| PegInsertion BC 26% | 0.495 | 0.549 | 0.664 | 0.000 | 0.099 ± 0.140 | 0.000, 0.000, 0.296 |
| AntMaze RL 23% | 0.662 | 0.629 | 0.042 | 0.000 | 0.000 ± 0.000 | 0, 0, 0 |
| AntMaze BC 19% | 0.601 | 0.468 | 0.352 | 0.000 | 0.149 ± 0.084 | 0.251, 0.150, 0.045 |
| **平均（6 設定）** | 0.647 | 0.627 | 0.511 | 0.000 | **0.195** | |

![curves](fig_exp_ibrl_curves.png)

## 解讀

1. **IBRL soft 只在 Peg RL 老師那格和表格打平**（0.633，介於 const BC 與 Soft Q-filter 之間），其他五格全輸，平均 0.195。
2. **失敗模式一致**：還沒有成功就沒有獎勵，兩個動作的 Q 差距接近 0，σ(0/0.2) = 0.5，soft 規則退化成每一步丟硬幣選老師或學生；
   弱老師的動作序列被打斷，連老師本身的成功率都拿不到，學生永遠看不到成功。失敗的 run 老師執行比例一直停在 0.37–0.48。
3. **成功與否是「能不能起步」的二元現象**：在 0.5–1M 步內拿到第一批成功的 run，Q 開始有鑑別力、老師比例降到 0.13–0.35，之後正常學到 0.75–0.98；
   否則整段 0。同一設定的 seed 因此兩極（StackCube RL：0.31 / 0.00 / 0.57；Peg BC：0 / 0 / 0.30）。
4. **AntMaze RL 老師**：成功率 0 但 Q 值 35–47，表示訓練時（老師混合執行）常走到終點拿獎勵，eval 時學生單獨走到不了：學生學成「靠老師帶路」。
   這裡和表格一樣只評學生；IBRL 原論文測試時也用 Q 比較在老師與學生間選動作，若要照原版協議需另存 critic 再評。
5. 老師在 pod 上重新驗證過，六個都與表格的成功率一致（`run_data/teacher_check/`），不是環境版本問題。

## 檔案

- `results.md` / `results.json`：對照表與每 seed 數字；`run_data/<老師>/ibrl_soft-s<seed>/{metrics.jsonl,run.json}`：18 個 run 的原始 eval 列；
  `run_data/teacher_check/`：老師驗證；`run_data/chain_status.txt`：鏈的時間軸（開頭 14:40 的 4 行 FAILED 是第一次沒 W&B 金鑰啟動後手動停掉的，不是真失敗）。
- 程式：`experiments/exp6_sac_lqbc.py`（bootstrap）、`experiments/exp_001_sac_baselines.py`（arm `ibrl_soft`）、`scripts/run_exp_ibrl.sh`、`experiments/exp_ibrl_results.py`。
