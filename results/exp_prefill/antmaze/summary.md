# exp_prefill_4：AntMaze-UMaze（RL 23% + BC 19% 老師），前 100K 步老師預填 + Soft Q-BC

> 狀態：✅ 完成（2026-12-23 22:05，6/6 runs，3080 Ti server GPU 1，約 3.2 小時，3 個同時跑）。計畫：`roadmap/exp_prefill_4_antmaze.md`。
> 重算：`python experiments/exp_prefill_antmaze_results.py`（CPU，讀 `runs/tmp2/exp_prefill/antmaze/`，沒有則讀 `run_data/`）。
> W&B：online 登入失敗（API key 沒有 `RL-finalproject` 的權限），6 個 run 都是 offline 紀錄，未上傳。

![fig](fig_prefill_antmaze.png)

## 問題

`EXP_M1` / `EXP_M1-c` 的 AntMaze-UMaze 上，0% 老師執行的 Soft Q-BC 在兩個老師上都輸給 const BC（RL 23%：0.629 對 0.662；BC 19%：0.468 對 0.601）。
先讓老師執行前 100K 步把 (s, a_T, r, s′) 填進 replay，之後回到 0% 老師執行的 Soft Q-BC，能不能在兩個老師上都超越 const BC、Soft Q-BC，並拉開與 JSRL 的差距？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | D4RL `maze/antmaze-umaze`（`experiments/maze_env.py`，gymnasium-robotics 1.2.4、MuJoCo 2.3.7），稀疏獎勵，horizon 700 |
| 老師 | RL：`teachers/maze/antmaze-umaze_td3_19pct.pt`（512 局 0.225）；BC：`teachers/maze/antmaze-umaze_n100.pt`（256 局 0.191） |
| 學習器 | `exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0 --utd 0.5 --teacher-prefill-steps 100000`，256×256 LayerNorm twin critic |
| 預填 | 前 100,000 步老師執行並寫進 replay（計入 2M 總步數），這段不做梯度更新；之後 0% 老師執行 |
| 步數／seeds | 2M 步，seeds 0 1 2，兩個老師各 3 個，共 6 runs |
| 環境數 | 32 訓練 envs、32 評估 envs |
| 評估 | 每 50K 步 64 局，學生單獨策略；AUC = 40 次評估的 success_at_end 平均，last-5 = 最後 5 次平均 |
| 程式 | dev `fa5994a`；torch 2.5.1+cu124 |

## 組別

| 組 | 誰執行／怎麼用老師 | 角色 |
|---|---|---|
| Prefill-100k + Soft Q-BC | 老師執行前 0.10M 步，之後學生執行，Soft Q-filter BC（T=0.3） | 實驗組（本實驗） |
| RL + const BC | 學生執行，BC 權重固定 0.33 | 對照組（EXP_M1 / EXP_M1-c） |
| Soft Q-BC | 學生執行，Soft Q-filter BC，沒有預填 | 對照組（EXP_M1 / EXP_M1-c） |
| JSRL | 老師執行前段（RL 老師平均 0.44M 步、BC 老師 0.28M 步） | 對照組（EXP_M1 / EXP_M1-c） |
| Hard Q-BC、E1、SAC | 見 `results/EXP_M1` | 對照組 |

## 結果（3 seeds，mean ± SD）

| 老師 | 方法 | 老師執行步數 | AUC | last-5 |
|---|---|---|---|---|
| RL 23% | RL + const BC | 0 | 0.662 | 0.729 |
| | Soft Q-BC | 0 | 0.629 | 0.721 |
| | JSRL | 0.44M | 0.042 | 0.101 |
| | **Prefill-100k + Soft Q-BC** | **0.10M** | **0.589 ± 0.018** | **0.667 ± 0.034** |
| BC 19% | RL + const BC | 0 | 0.601 | 0.801 |
| | Soft Q-BC | 0 | 0.468 | 0.688 |
| | JSRL | 0.28M | 0.352 | 0.507 |
| | **Prefill-100k + Soft Q-BC** | **0.10M** | **0.610 ± 0.011** | **0.781 ± 0.023** |

各 seed 數值與同 seed 的對照見 [`results.md`](results.md)。

前 0.5M 步的 AUC（RL 老師）：預填 0.292，const BC 0.436，Soft Q-BC 0.408；BC 老師的預填為 0.261。預填版第一次達到 0.5 在 0.35M 到 0.50M 步。

## 判讀（計畫 §4 事先定好的標準，同 seed 配對比較）

1. **對比 0% 執行的方法**
   - RL 23%：**不成立，而且反向。** 對 const BC −0.073（0/3 seed 領先），對 Soft Q-BC −0.040（0/3）。
   - BC 19%：**不成立。** 對 Soft Q-BC +0.142（3/3）成立，但對 const BC 只有 +0.010（2/3），沒有達到 +0.03 且 3/3。
2. **對比 JSRL：成立。** 兩個老師都大幅領先，RL 老師 +0.547（3/3），BC 老師 +0.258（3/3），而且老師執行步數較少（0.10M 對 0.44M / 0.28M）。
3. **跨老師穩健性：成立。** 6/6 runs 的 last-5 ≥ 0.5（RL 老師 0.647 到 0.706，BC 老師 0.756 到 0.800）。

## 結論

- BC 19% 老師：預填把 Soft Q-BC 的 AUC 從 0.468 拉到 0.610，seed 間差異也變小（原本 s1 只有 0.301），**追平 const BC，但沒有超過**。
- RL 23% 老師：預填**讓 AUC 下降**，三個 seed 都比沒有預填的 Soft Q-BC 和 const BC 低。曲線在 0.5M 步後追上，最終成功率相近，差距幾乎都來自前 0.3M 步。
- 兩個老師都明顯贏 JSRL。

## 限制

- 每組只有 3 個 seed，評估每次 64 局（單點誤差約 ±0.06）。
- RL 老師上 AUC 下降的原因是**推測**：預填期間（前 100K 步）學生完全不更新，而對照組從第 10K 步就開始學，起步晚了一截；沒有做「預填但同時更新」的對照來驗證。
- 和 exp_prefill_2 一樣，缺「預填 + const BC」與「預填 + 純 SAC」對照，BC 老師上的增益無法歸因給 Q-filter 還是 replay 裡多出的老師資料。
- BC 老師的對照組在 repo 裡沒有原始曲線（EXP_M1 在另一台機器跑），圖中只能畫成 AUC 虛線。

## 檔案

`results.md` / `results.json`（含逐條判定與同 seed 配對差）、`run_data/prefill100k_soft_lqbc_{td3_19pct,n100}_s{0,1,2}/{metrics.jsonl,run.json}`、`run_data/status`。
RL 老師對照曲線來自 `results/exp_plot/run_data/EXP_M1/td3_19pct/`（表格本身的 run）。原始 run：3080 Ti server `~/Q_temperture/runs/tmp2/exp_prefill/antmaze/`。
