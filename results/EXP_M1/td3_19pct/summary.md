# EXP_M1-c：AntMaze-UMaze 換成 RL（TD3）老師，只查詢老師的方法變好、讓老師執行的方法崩潰

> 狀態：✅ 完成（2026-12-20 06:16，18/18 runs，3080 Ti server GPU 1）。計畫：`roadmap/EXP_M1_td3_teacher.md`。
> 重畫：`python experiments/exp_m1c_results.py`（CPU，讀 `runs/tmp2/EXP_M1/antmaze-umaze-td3_19pct/` 與 `results/EXP_M1/results.json`）

![EXP_M1-c](fig_EXP_M1c.png)

## 問題

EXP_M1 用 BC 老師（n100，19.1%）時，`const_bc`（固定權重 BC、沒有 Q-filter）贏 `soft_lqbc`，`soft_lqbc` 對 `jsrl` 不分勝負。
在 PegInsertionSide（exp_002）只把老師從 BC 換成 RL，排序就翻轉了。本實驗在 AntMaze 上做同樣的對照：
**同一任務、強度相近的老師，只把 BC 老師換成 RL（TD3）老師**，各方法的排序會不會改變？

- **H1**：`soft_lqbc` 對 `jsrl` 的 AUC 領先是否變大？
- **H2**：`soft_lqbc` 是否贏 `const_bc`（Q-filter 的篩選是否開始有用）？
- **H3／H4**：是否超越老師、是否贏純 SAC？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | D4RL `maze/antmaze-umaze`（gymnasium-robotics 1.2.4，MuJoCo 2.3.7），**sparse**（到目標每步 1，否則 0），$H=700$，continuing |
| 老師 | `teachers/maze/antmaze-umaze_td3_19pct.pt`：TD3（256×256）從零訓練，訓練老師時用 dense `geodesic_progress` 獎勵（見下），第 2,850,016 步快照；512 局 `success_at_end` **0.225**、`success_once` 0.281。對照：BC n100 0.191／0.211（256 局） |
| 離線資料 | 無（zero-demo） |
| 步數 | 2M |
| Seeds | 0、1、2 |
| 環境數 | 32（評估 32 個環境、每 50k 步 64 局） |
| 學習器 | SAC，UTD 0.5，與 EXP_M1 完全相同（`run_exp_m1.sh` 的 `COMMON`） |
| 探索 | SAC 隨機策略；`e1`、`jsrl` 另有老師執行的步 |
| 評估 | 學生確定性策略，主指標 `success_at_end`；AUC = 40 次評估平均，last-5 = 最後 5 次平均 |

老師訓練用的獎勵（只用在訓練老師，學生看不到）：
$r_t=\mathrm{clip}\big(10\,(d_{\text{geo}}(t-1)-d_{\text{geo}}(t)),-3,3\big)+\mathbb{1}[\text{success}_t]$，
$d_{\text{geo}}$ = 從螞蟻位置沿迷宮走到目標、不能穿牆的最短路徑長度（公尺）。
第一版用 $r=1-d_{\text{geo}}/D$（$D$ = 迷宮內最長路徑），5M 步成功率始終 0，卡在 U 字中段（roadmap §3.1–3.2）。

## 組別

| 組別 | 老師怎麼用 | 角色 |
|---|---|---|
| `soft_lqbc` | 每步查詢、不執行；BC 權重 $w=\sigma(\Delta Q/T)$，$T=0.3$，$\lambda_2=1$ | 實驗組（ours） |
| `lqbc` | 同上，$w=\mathbb{1}[\Delta Q>0]$ | 實驗組（hard） |
| `const_bc` | 同上，$w=0.33$（EXP_M1 裡 `soft_lqbc` 的平均權重），不看 critic | 關鍵對照組（H2） |
| `e1` | 老師執行一部分步，比例 $p=0.6\,(1-\text{EMA}_\text{學生成功率})$ | 對照組 |
| `jsrl` | 老師執行前綴，前綴長度依課程遞減 | 對照組（H1） |
| `tgrl` | 雙 actor、自動調整模仿係數 | 對照組 |
| `sac` | 不用老師（沿用 EXP_M1，兩種老師共用） | 下限 |

actor 損失（三個 BC 組）：$\mathcal{L}=\mathcal{L}_{\text{SAC}}+\lambda_2\,w(s)\,\lVert\mu_\pi(s)-a^T(s)\rVert_2^2$，
$\Delta Q=Q(s,a^T)-Q(s,\mu_\pi(s))$，$a^T(s)$ = 老師在 $s$ 的動作。

## 結果

TD3 老師（mean ± SD，n=3；每個 seed 的數字與全部配對比較見 [`results.md`](results.md)）：

| 組別 | 成功啟動 | AUC | last-5 | once-5 | 老師執行 | 老師查詢 |
|---|---|---|---|---|---|---|
| `const_bc` | 3/3 | **0.662 ± 0.016** | 0.729 ± 0.044 | 0.773 ± 0.051 | 0 | 2.00M |
| `soft_lqbc` | 3/3 | 0.629 ± 0.023 | 0.721 ± 0.010 | 0.764 ± 0.016 | 0 | 2.00M |
| `lqbc` | 3/3 | 0.563 ± 0.057 | 0.688 ± 0.024 | 0.729 ± 0.040 | 0 | 2.00M |
| `jsrl` | 0/3 | 0.042 ± 0.019 | 0.101 ± 0.042 | 0.116 ± 0.041 | 0.44M | 0.44M |
| `e1` | 0/3 | 0.025 ± 0.017 | 0.033 ± 0.052 | 0.040 ± 0.063 | 0.85M | 0.85M |
| `tgrl` | 0/3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 509M |
| `sac`（共用） | 0/3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 0 |

同一方法，BC 老師 n100（EXP_M1）→ TD3 老師的 AUC（各 n=3）：

| 組別 | AUC BC | AUC TD3 | 差 | 成功啟動 BC → TD3 |
|---|---|---|---|---|
| `const_bc` | 0.601 | 0.662 | +0.061 | 3/3 → 3/3 |
| `soft_lqbc` | 0.468 | 0.629 | +0.161 | 3/3 → 3/3 |
| `lqbc` | 0.000 | 0.563 | **+0.563** | 0/3 → 3/3 |
| `jsrl` | 0.352 | 0.042 | **−0.310** | 2/3 → 0/3 |
| `e1` | 0.271 | 0.025 | **−0.246** | 1/3 → 0/3 |
| `tgrl` | 0.000 | 0.000 | 0 | 0/3 → 0/3 |

`jsrl` 的老師前綴（seed 0）：25 萬步 560 步 → 75 萬步 70 步 → **100 萬步降到 0**；前綴 > 0 時帶路 episode 的訓練回報 112–233（有走到目標），
前綴歸零後掉到 0–60，學生評估成功率之後一直 ≤ 0.19。`e1` 的老師比例一直約 0.40–0.48。

## 判讀

照 roadmap §6 事先定好的標準（「A 勝 B」= 同 seed 配對差 ≥ 0.03 且 3/3 同向）：

1. **H1 成立**：`soft_lqbc` − `jsrl` 的 AUC 差從 BC 老師的 +0.116（2/3 同向，不分勝負）變成 TD3 老師的 **+0.587（3/3 同向，`soft_lqbc` 勝）**，差距變化 +0.471 ≥ 0.03。
2. **H2 不成立**：TD3 老師下 `soft_lqbc` − `const_bc` AUC −0.033（0/3 同向，**`const_bc` 勝**）；last-5 −0.008（不分勝負）。
   差距從 BC 老師的 −0.133 縮小 0.099，差一點未達「部分成立：差距縮小」的門檻 0.10。
3. **超越老師成立**：`const_bc`、`lqbc`、`soft_lqbc` 的 last-5（0.69–0.73）≥ $s_T+0.05=0.275$，且 3/3 seeds > $s_T$。
4. **贏純 SAC**：`const_bc`、`lqbc`、`soft_lqbc`、`jsrl` 的 AUC 勝 `sac`（`jsrl` 只贏 0.042，因為 `sac` 全為 0）。

另外：`soft_lqbc` 勝 `lqbc`（AUC +0.066，3/3）；`lqbc` 輸 `const_bc`（−0.099，0/3）。

## 結論

- **老師類型決定哪一類方法有效。** 換成 RL 老師後，只查詢老師動作的三個方法 AUC 全部上升（+0.06 到 +0.56），讓老師執行的 `jsrl`、`e1` 崩潰（−0.25 到 −0.31、0/3 成功啟動）。
  方向和 exp_002（PegInsertionSide）、exp_001（StackCube n75 vs 18pctRL）一致，這次幅度最大。
- **Q-filter 的篩選在 AntMaze 上仍沒有證明有用。** 換成 RL 老師後 `soft_lqbc` 與 `const_bc` 的差距縮小，但 `const_bc` 仍略勝（AUC）、last-5 相同。
  目前看到的效果主要來自「查詢老師動作來模仿」，不是 Q-filter 挑對了要模仿的狀態。
- soft 優於 hard：`soft_lqbc` 3/3 勝 `lqbc`；`lqbc` 在 BC 老師下完全啟動不了，在 RL 老師下可以啟動。

## 限制

- 3 seeds；`soft_lqbc` vs `const_bc` 的差距（−0.033）只略大於判定門檻 0.03。
- 兩個老師強度不完全相同：TD3 老師 end 高 3.4 個百分點、once 高 7.0 個百分點；
  而且 TD3 老師是用 dense progress 獎勵練出來的（BC 老師來自 D4RL 軌跡），兩者差的不只「BC vs RL」這一點。
- TD3 老師只練一次（seed 42）、只有一個快照；用學生端載入路徑另測 64 局為 end 0.156／once 0.219，在 64 局的抽樣誤差（約 ±0.05）內。
- BC 老師的結果在 RLLab 跑、TD3 老師的在 3080 Ti server 跑（設定、步數、seed 相同，SPS 不同）；BC 那側只有 `results.json` 的彙總數字，圖中沒有 BC 的曲線。
- **推測（未驗證）**：`jsrl` 崩潰是因為課程在 100 萬步就把前綴縮到 0，學生學到的是「從老師帶到的位置接著走」，不是從起點自己走；
  `lqbc` 在 RL 老師下能啟動，可能是 RL 老師的動作比較貼近 critic 的價值判斷，比較常通過 $\Delta Q>0$。兩者都需要 accept rate／前綴與學生回報的進一步分析。
- 查詢成本：三個 BC 組每一步都查詢老師（2.00M 次），`jsrl` 用了 0.44M 個老師執行步；本實驗假設「查詢便宜、執行昂貴」。

原始資料：`runs/tmp2/EXP_M1/antmaze-umaze-td3_19pct/`（3080 Ti server，`~/Q_dev`）；老師訓練：`/tmp2/kevinlien/Q_temperture/artifacts/EXP_M1_td3/`（`teacher.log`、`teacher_prog.log`、`teachers/`）。
