# exp_prefill_2：PegInsertionSide RL 19% 老師，前 100K 步老師預填 + Soft Q-BC

> 狀態：✅ 完成（2026-12-23 21:50，3/3 runs，RunPod A100 SXM 80GB，約 2 小時，3 個同時跑）。計畫：`roadmap/exp_prefill_2_peginsertion_rl.md`。
> 重算：`python experiments/exp_prefill_results.py peg_rl [--wandb]`（CPU，讀 `run_data/`）。
> W&B：project `exp_prefill`（entity Brasil_volleyball），group `exp_prefill-peg-rl`；figure run `exp_prefill_peg_rl_results`。

![fig](fig_prefill_peg_rl.png)

## 問題

表格裡 PegInsertion RL 老師那格，0% 老師執行的 Soft Q-BC（0.651）輸給 const BC（0.700）。先讓老師執行前 100K 步把 (s, a_T, r, s′) 填進 replay，
之後回到 0% 老師執行的 Soft Q-BC，能不能緩解早期 OOD 偏差與探索瓶頸，超越 const BC、Soft Q-BC 與 JSRL？

## 設定

和計畫完全一致：`exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0 --teacher-prefill-steps 100000`，老師
`teachers/peginsertionside/peg_td3_25pct.pt`（pod 上重測 0.180），PegInsertionSide-v1 sparse pd_joint_delta_pos、256 envs、4M 步（含預填）、
每 50K 步評 128 局學生單獨策略、seeds 0 1 2。程式 dev `fa5994a`；環境 mani_skill 3.0.0b21 / sapien 3.0.3 / torch 2.16。

## 結果（AUC，3 seeds）

| 方法 | 老師執行步數 | AUC | last-5 | 各 seed AUC |
|---|---|---|---|---|
| RL + const BC（表格） | 0 | 0.700 | 0.942 | 0.706, 0.673, 0.720 |
| Soft Q-BC（表格） | 0 | 0.651 | 0.944 | 0.673, 0.642, 0.639 |
| JSRL（表格） | 0.28M | 0.586 | 0.930 | 0.562, 0.600, 0.597 |
| IBRL soft（exp_ibrl） | 每步選 | 0.633 | 0.935 | 0.612, 0.630, 0.656 |
| SAC（表格） | 0 | 0.000 | 0.000 | |
| **Prefill-100k + Soft Q-BC** | **0.10M** | **0.695 ± 0.025** | **0.958 ± 0.014** | 0.719, 0.670, 0.697 |

三個 seed 都在 1.25M 步第一次達到 0.8，之後穩在 0.9 以上；2M 步後 soft 權重平均 0.35 到 0.37、Q 值 94 到 96，與表格的 Soft Q-BC 相同。

## 判讀（計畫 §4 事先定好的標準）

1. **對比 0% 執行的方法：不成立。** 對 Soft Q-BC +0.044（3/3 seed 領先），但對 const BC −0.005（只有 1/3 seed 領先）。需要兩者都 ≥ +0.03 且 3/3。
2. **對比 JSRL：成立。** 用 0.10M 老師步（JSRL 0.28M）領先 +0.109，3/3 seed 同向。
3. **最終成功率：3/3 seed last-5 ≥ 0.90**，SD 0.014；最終值是所有方法裡最高的（0.958 對 const BC 0.942、Soft Q-BC 0.944）。

## 解讀

- 預填把 Soft Q-BC 在這格的弱點補回來：從輸 const BC 0.05 變成打平，起步期（0.5M 到 1.5M）的曲線幾乎和 const BC 重疊，最終成功率略高。
- 但沒有超過 const BC。和 StackCube n200 的 Arm B（+0.10 AUC）不同，這裡的老師只有 19%，100K 步預填裡大多是失敗軌跡，帶來的訊號有限。
- **歸因還不能下結論**：缺「預填 + const BC」與「預填 + 純 SAC」兩個對照，無法區分增益來自 Q-filter 還是來自 replay 裡多了 100K 步老師資料。
  建議在後續 exp_prefill 設定加上這兩組（每設定多 6 個 run），否則結果只能寫成「預填讓 Soft Q-BC 追平 const BC」。
- 對照 JSRL 的勝出要誠實標註：預填等於老師執行 0.10M 步，這個方法已不屬於 2×2 矩陣「老師不執行」那一格。

## 檔案

`results.md` / `results.json`（含逐條判定）、`run_data/prefill100k_soft_lqbc_peg_rl_s{0,1,2}/{metrics.jsonl,run.json}`、
`run_data/ref/const_bc_td3_25pct_wandb.json`（圖中 const BC 曲線，來自共用 W&B project `RL-finalproject` group
`exp_002-peginsertionside-td3_25pct-4m`，4 seeds，AUC 0.693；表格的 0.700 是 exp_final_3a_ii 的 3 seeds）、`run_data/chain_status.txt`。
Soft Q-BC 與 JSRL 的曲線來自隊友 2026-12-23 補進 repo 的 `results/exp_plot/run_data/exp_final_3a_ii/peg_rl22/`（表格本身的 run）。
