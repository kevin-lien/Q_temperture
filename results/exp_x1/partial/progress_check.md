# 尚未完成／NOT FINISHED — exp_x1 X3：進度模型 P 的檢查（G1–G4）

> 進度模型：`/home/kevinlien/Q_temperture/teachers/stackcube_progress_demos200.pt`（k = 5，g = 0.295）。產生：`experiments/exp_x1_progress_check.py`。

![progress check](fig_progress_check.png)

| 老師 rollout | episodes | 成功率 | 動作雜訊 |
|---|---:|---:|---:|
| `det.pt` | 1024 | 0.479 | 0.0 |
| `noise03.pt` | 1024 | 0.000 | 0.3 |

| 檢查 | 規則（事先定好） | 結果 | 判定 |
|---|---|---|---|
| G1 | 驗證 demo，episode 內 Spearman 中位數 ≥ 0.9 | 中位數 1.000（最小 0.956） | ✅ 通過 |
| G2 | P(s_T) 分辨成功／失敗，AUROC ≥ 0.85 | 0.899（成功平均 0.9946266412734985，失敗平均 0.6059844493865967） | ✅ 通過 |
| G3 | 方塊 A 舉起後掉回桌面，5 步內 P 降 ≥ 0.2 的比例 ≥ 70% | 655 個事件，84.3% | ✅ 通過 |
| G4 | 成功 episode 的平均 w > 失敗 episode | 成功 0.257646577169965，失敗 0.26897863202443667 | ❌ 沒通過 |

預覽（確定性老師）：w > 0 的列佔可用列 69.4%；被選中的列裡來自失敗 episode 的比例 46.8%。

**全部通過：否 → 停下來跟使用者報告（roadmap X3’）**
