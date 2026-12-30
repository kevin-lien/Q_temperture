# exp_teacher_robust：老師的動作序列被打斷後還剩多少成功率？

> 目的：檢驗報告 §6「老師在哪裡有能力，和它在哪裡被查詢」的假說。只評估老師，不訓練學生。

## 問題／假說

- **H**：BC 老師只在 demo 附近有能力，動作序列一被打斷就很快失敗；RL 老師是在自己探索過的大範圍狀態上訓練的，比較不怕被打斷。
- **預測**：同樣的干擾下，BC 老師保留的成功率比例比強度相近的 RL 老師低。

## 設定

| 項目 | 內容 |
|---|---|
| 老師 | 報告主表的六位：StackCube `rl14`（`teachers/stackcube_18pct.pt`）、`n75`；PegInsertion `peg_rl22`（`peg_td3_25pct.pt`）、`peg_bc25`；AntMaze `td3_19pct`、`n100` |
| 環境 | 與主表相同：StackCube-v1 `pd_ee_delta_pos`、PegInsertionSide-v1 `pd_joint_delta_pos`、`maze/antmaze-umaze`，稀疏獎勵 |
| 回合數 | ManiSkill 1024（256 envs）、AntMaze 256（32 envs）；eval seed 90000（同 `exp_final_teacher_check.py`） |
| 干擾 | `alone`、`noise0.1`、`step_rand05`、`step_rand10`、`step_rand25`、`step_rand50`、`seg10_rand50`（隨機動作＝在 [−high, high] 均勻抽樣） |
| 程式 | `experiments/exp_teacher_robustness.py`，測試 `experiments/test_exp_teacher_robustness.py` |

## 指標（符號）

- $`S_p`$：干擾模式 $`p`$ 下的 success at end（回合最後一步成功的比例）。
- 保留率 $`R_p = S_p / S_{\text{alone}}`$。
- 差距 $`D_p = R_p^{\text{RL}} - R_p^{\text{BC}}`$（同一個任務的 RL 老師減 BC 老師）。

## 判讀標準（事先定好，跑完不改）

> **修改紀錄（2026-12-26 17:10，smoke 之後、正式之前）**：smoke（StackCube，64 回合）中兩位老師在 `step_rand25` 都是 0（地板效應），原本以 `step_rand25` 為主要指標會讓 $`D`$ 恆為 0。因此加入 `step_rand05`、主要指標改為 `step_rand10`、回合數加倍。以下為修改後的標準，正式跑完不再改。

1. 主要指標：$`D_{\text{step\_rand10}}`$。
2. **H 成立**：3 個任務中至少 2 個 $`D_{\text{step\_rand10}} \ge 0.15`$，而且沒有任何任務 $`D_{\text{step\_rand10}} \le -0.15`$。
3. **H 不成立**：至少 2 個任務 $`D_{\text{step\_rand10}} < 0.05`$。
4. 介於兩者之間：不確定，報告只寫「部分支持」。
5. 輔助：`step_rand05`、`noise0.1`、`step_rand25`、`seg10_rand50` 的 $`D_p`$ 方向是否一致；兩位老師都 $`S_p \le 0.02`$ 的模式不計入（地板）。

## 步驟

| 步 | 做什麼 | 過關條件 |
|---|---|---|
| 1 | CPU 測試（假環境） | `test_exp_teacher_robustness.py` 印出 ok |
| 2 | Smoke：StackCube 兩位老師，64 回合 | `alone` 接近存檔成功率（±0.05）。✅ 2026-12-26：rl14 0.156、n75 0.141 |
| 3 | 正式：六位老師 | 每位老師 `alone` 與存檔值差 ≤ 0.04。✅ 2026-12-26 17:33（最大差 0.027） |
| 4 | 成果 | `results/exp_teacher_robust/`：表、圖、`summary.md`。✅ 判定：不確定（部分支持） |

## 預計時間

GPU 1，ManiSkill 每位老師約數分鐘；AntMaze 是 CPU MuJoCo，每位老師約 5–15 分鐘（估計）。
