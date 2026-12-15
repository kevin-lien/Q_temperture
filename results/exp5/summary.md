# exp5：少量示範 + 線上互動 —— 新 IL+RL 方法 vs RLPD／IBRL（凍結協定）

> 狀態：🔄 進行中（2026-12-14 20:20）。**協定 v3（與團隊對齊）**：StackCube-v1、H=50、隊友的 BC 老師 bc25（21.9%）／bc50（46.7%）、200 條官方 RL demo 預載、3M 步、256 envs／UTD 0.125、3 seeds。Phase 0（RLPD、IBRL soft、JSRL）準備啟動。v1（MP demo + BC ≤1.6%）、v2（30% RL 老師）作廢，紀錄見 research_log。
> 計畫：`roadmap/exp5_protocol.md`（凍結協定，改任何一欄要先問使用者）；研究紀錄與調參計數：`research_log.md`。
> 重畫：`python experiments/exp5_results.py --root runs/exp5/<任務>/d<N> --layout arm --out results/exp5/<任務>_d<N>`（每個任務／demo 數一組）；校準圖：`--root runs/exp5/calib/PickCube-v1_d50 --layout cfg --max-steps 500000`
> W&B：專案 `Brasil_volleyball/exp5-il-rl`，group `exp5-<任務>-d<N>`（`exp5-calib*`、`bench` 是校準和速度測試）。

![exp5 校準（PickCube d50，RLPD，500k 步）](fig_calib_pickcube_d50.png)

## 問題
在「少量示範（10／50 條）＋ 1M 步線上互動、sparse reward」下，能不能設計一個 IL+RL 方法，樣本效率或 1M 步成功率勝過現有最強 baseline（RLPD、IBRL；文獻對照 JSRL、AWAC、SPReD，見 `docs/related_methods.md`）？
exp5 和 exp0–4 的差別：exp0–4 用的是**預先訓練好的 RL 老師**（成功率 13–54%）；exp5 的老師只能從**少量 motion-planning 示範**學出來，而且評估協定事先凍結，所有方法共用。

## 設定
| 項目 | 值 |
|---|---|
| 環境 | ManiSkill3 PickCube-v1／StackCube-v1／PegInsertionSide-v1，state obs，sparse reward，horizon 100／200／300，`ignore_terminations=True` |
| 控制 | PickCube、StackCube `pd_ee_delta_pos`（4 維）；Peg `pd_ee_delta_pose`（7 維） |
| 示範 | ManiSkill 官方 motion-planning demo，轉到上述控制模式後在我們的物理下依序重播，重播失敗者丟掉：PickCube 丟 3／5 條（d10／d50）、StackCube 1／13、Peg 0／0。檔案 `runs/demos/mp_<任務>_d<N>.pt` |
| BC 老師（IBRL 用） | IBRL recipe：3×1024 MLP、dropout 0.5、lr 1e-4、200k 步、128 episodes 選 checkpoint。**成功率全部 ≤ 1.6%**（512 episodes）：PickCube 0.4%／0.4%、StackCube 0／0、Peg 0.2%／0（d10／d50）。診斷：loss 收斂到 3e-4，rollout 會接近方塊、抓到 25%，但累積誤差後不會放置，不是 bug |
| 線上預算 | 1M 環境步（評估不計） |
| seeds | 5（0–4），回報 mean ± 95% CI（t 分布）與 SD |
| 環境數／UTD | **64 envs，UTD 0.5**（校準後凍結，所有方法共用；見下） |
| 學習器 | TD3（IBRL）／SAC + 10 LayerNorm critics（RLPD），256×2 網路、γ 0.9、lr 3e-4、batch 256；CUDA graph 加速 |
| 評估 | 每 50k 步 128 episodes，deterministic actor；最終值 = 最後 3 次評估平均 |
| 運算 | RTX 5070 Laptop 8 GB，2 個 run 並行，每個 run 約 25 分鐘（1M 步） |

## 組別
| 組 | 怎麼用示範／老師 | 角色 |
|---|---|---|
| RLPD | 示範放進 replay，對半取樣（128 離線 + 128 線上），SAC，10 critics | 對照組（最強 RL 類 baseline） |
| IBRL soft | BC 老師與學生共同提議動作，Q 選誰執行（T=0.2 soft），**TD target 也在兩者中取 max** | 對照組（最強 IL 引導類 baseline） |
| 新方法（研究迴圈） | 待定，每輪 3 個想法 → pilot（1 任務 2 seeds）→ 全協定 | 實驗組 |

### 校準（算 baseline 調參 1 次）
PickCube d50，RLPD，500k 步，2 seeds：

| 設定 | 500k 步成功率（最後 3 次評估） | 到 0.9 的步數 | 吞吐 | 1M 步耗時 |
|---|---|---|---|---|
| 64 envs／UTD 0.5 | **0.995 ± 0.007**（2 seeds） | 325k | ~470 sps（電池）→ ~700 sps（插電） | ~25 分 |
| 256 envs／UTD 0.125 | 0.005（1 seed；seed 1 因筆電睡眠卡住中止） | 未達 | ~1100 sps | ~15 分 |
| 32 envs／UTD 1.0 | 只在 StackCube d10 試過（0） | — | ~250 sps | ~67 分 → 超過 1 小時上限，排除 |

StackCube d10 上三種設定全部 0，沒有鑑別力，所以改用 PickCube d50 校準。詳細表：`calib_pickcube_d50.md`。

## 結果
🔄 尚未完成。目前只有 StackCube d10（**NOT FINISHED**，4/5 seeds，部分 run 跑到 450k）：RLPD 0.000 ± 0.000、IBRL soft 0.000 ± 0.000。
完成後每個任務／demo 數一張表（mean ± SD、5 seeds、到 0.5／0.9 的步數），總表寫在 `results/baselines.md`。

## 判讀（事先定好）
1. Phase 0 baseline 合理：RLPD 在 PickCube d50 應在 1M 步內學會（校準已顯示 500k 步 ≈ 100%）；若所有任務、所有 baseline 都是 0，先除錯再進研究迴圈。
2. 新方法「勝過」的定義：在 ≥ 2 個任務上，1M 步成功率的 95% CI 高於最強 baseline，**或**到 0.5 的步數中位數少 ≥ 30%，且沒有任務顯著變差。
3. 新方法調參次數 ≤ baseline 調參次數（目前 baseline：1 次校準）。

## 結論
尚無。

## 限制
- BC 老師接近 0%：IBRL 的起點等於「幾乎沒有老師」，IBRL 的表現會低於論文（論文用 image obs + 更多 demo）。這是協定的一部分，不調。
- 任何論文都沒在 ManiSkill3 這三個任務上回報 RLPD／IBRL 數字，只能對照趨勢，不能對照絕對值。
- 1M 步、sparse reward 下 StackCube 和 Peg 很可能所有 baseline 都是 0；若如此，鑑別力只剩 PickCube（推測，待 Phase 0 完成）。

原始資料：`runs/exp5/<任務>/d<N>/s<seed>-<arm>/`（metrics.jsonl、run.json、worker.log）；校準 `runs/exp5/calib/`；示範 `runs/demos/mp_*`；老師 `runs/teachers/bc_*`；狀態 `runs/exp5/status.log`。
