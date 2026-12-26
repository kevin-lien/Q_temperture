# exp_teacher_robust：老師的動作被打斷後還剩多少成功率？

> 狀態：✅ 完成（2026-12-26 17:33，6 位老師 × 7 種干擾，3080 Ti server GPU 1，1444 秒）。計畫：`roadmap/exp_teacher_robust.md`。
> 重畫：`python experiments/exp_teacher_robust_results.py --log runs/exp_teacher_robust/formal.log --out results/exp_teacher_robust`

![exp_teacher_robust](fig_exp_teacher_robust.png)

## 問題

報告 §6 對 Q2 的解釋是「老師在哪裡有能力，和它在哪裡被查詢」：BC 老師只在 demo 附近有能力，RL 老師比較廣。如果是這樣，動作序列被打斷（被推到不熟悉的狀態）時，BC 老師保留的成功率應該比強度相近的 RL 老師低。

## 設定

| 項目 | 內容 |
|---|---|
| 環境 | StackCube-v1（`pd_ee_delta_pos`）、PegInsertionSide-v1（`pd_joint_delta_pos`）、`maze/antmaze-umaze`，稀疏獎勵 |
| 老師 | 主表六位：`rl14`／`n75`、`peg_rl22`／`peg_bc25`、`td3_19pct`／`n100`（確定性、凍結） |
| 學生 | 無（只評估老師） |
| 回合數 | ManiSkill 每格 1024（256 envs）、AntMaze 每格 256（32 envs），eval seed 90000 |
| 干擾 | `alone`、`noise0.1`、`step_rand05`／`10`／`25`／`50`（每步以該機率換成均勻隨機動作）、`seg10_rand50`（每 10 步一段，機率 0.5 整段隨機） |
| seeds | 每位老師一次評估（不是訓練 seed） |

符號：
- $`S_p`$：干擾 $`p`$ 下的 success at end。
- 保留率 $`R_p = S_p / S_{\text{alone}}`$。
- 差距 $`D_p = R_p^{\text{RL}} - R_p^{\text{BC}}`$（同任務 RL 老師減 BC 老師）；SE 用二項分布的 delta method 近似。

## 組別

| 組 | 內容 | 角色 |
|---|---|---|
| RL 老師 | TD3＋dense 獎勵早停 | 實驗組（假說預測較穩） |
| BC 老師 | MLP BC（IBRL 配方） | 實驗組（假說預測較脆弱） |
| `alone` | 不干擾 | 對照（也驗證成功率與存檔值一致，差 ≤ 0.03） |

## 結果

主要指標 `step_rand10`（完整表見 [results.md](results.md)）：

| 任務 | $`S_{\text{alone}}`$ RL／BC | $`R`$ RL | $`R`$ BC | $`D`$ (SE) |
|---|---|---:|---:|---:|
| StackCube | 0.138／0.132 | 0.33 | 0.04 | **+0.28** (0.06) |
| PegInsertion | 0.205／0.250 | 1.54 | 0.27 | **+1.26** (0.12) |
| AntMaze | 0.223／0.164 | 0.91 | 1.10 | −0.18 (0.26) |

## 判讀（照計畫中 smoke 後、正式前定好的標準）

1. 至少 2 個任務 $`D \ge 0.15`$：**成立**（StackCube、PegInsertion）。
2. 沒有任務 $`D \le -0.15`$：**不成立**（AntMaze −0.18，但在 1 個 SE 內）。
3. → 判定：**不確定（部分支持）**。
4. 輔助：兩個操作任務在 `step_rand05`、`noise0.1`、`seg10_rand50` 上方向一致（RL 較穩）；AntMaze 輕度干擾下兩者都不掉（甚至上升），只有 `step_rand25` RL 較穩（0.54 vs 0.21）。

## 結論

- 在兩個操作任務上，BC 老師一被打斷就快速失敗，RL 老師穩得多，直接支持 §6 的解釋。
- AntMaze 上 BC 老師不脆弱，假說在這個任務不成立。事後觀察（看過資料才發現）：AntMaze 正好是 BC 老師時 JSRL 沒有贏 BC term 方法的任務，和框架的預測方向一致。
- 每步 50% 隨機時所有老師幾乎歸零，只有 Peg RL 老師剩 0.043，而 Peg RL 也是 Soft IBRL 唯一學得起來的設定（0.633）。推測兩者有關，但隨機動作只是學生動作的代理。

## 限制

- 每位老師只有一次評估，每個任務每種來源只有一位老師；老師來源和網路大小、訓練資料是混在一起的。
- 主要指標在 smoke 之後改過（地板效應），已在計畫中記錄。
- AntMaze 只有 256 回合，保留率的 SE 約 0.26–0.34。
- 推測：Peg RL 老師被干擾反而變好，可能是確定性策略會卡住、隨機動作把它推出來；未驗證。
- 這個測試沒有直接量老師在學生狀態上的能力（「從學生 checkpoint 狀態接手」的測試沒做）。

原始資料：server `~/Q_dev/runs/exp_teacher_robust/`（`formal.json`、`formal.log`、`smoke_stack.json`）。
