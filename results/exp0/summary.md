# exp0：重現 SPReD 論文的 FetchPush 結果

> 狀態：✅ 完成（5 個方法 × 5 seeds × 1M 步，25 個 run，3 小時 46 分）。計畫：`roadmap/roadmap_fix300.md`（白話版 `roadmap/roadmap_fix300_human.md`）。
> 重畫：`.envs/spred-fetchpush/bin/python -m repro.report_fix300 --run-root runs/fix300/formal-seeds012-gpu1 --run-root runs/fix300/formal-seeds34-gpu0 --label final`

![exp0](fig_fetchpush_styled.png)

## 問題
在一個公平、事先定好的協定下，能不能重現 SPReD（NeurIPS 2025）FetchPush 的圖 1 和表 1？

## 設定
| 項目 | 值 |
|---|---|
| 環境 | FetchPush（gymnasium-robotics） |
| 離線資料 | 作者提供的 demo（`Demonstrations/`） |
| 步數 | 1M |
| seeds | 5（0–4） |
| 學習器 | 各方法照論文；全部用同樣的 HER |
| 設定檔 | `configs/fetchpush-fair-serial.yaml`（凍結） |

## 組別
| 組 | 說明 |
|---|---|
| SPReD-E | 論文的方法 |
| RLPD、Q-filter、TD3、AWAC-r | 論文裡的對照組 |

## 結果（1M 時，mean ± SD，5 seeds）
| 方法 | 我們 | 論文表 1 |
|---|---|---|
| SPReD-E | **1.000 ± 0.000** | 0.984 ± 0.032 |
| RLPD | 0.952 ± 0.052 | 0.968 ± 0.016 |
| Q-filter | 0.824 ± 0.122 | 0.792 ± 0.016 |
| TD3 | 0.240 ± 0.293 | 0.304 ± 0.272 |
| AWAC-r | 0.224 ± 0.036 | 0.280 ± 0.076 |

完整的表（95% CI、第一次到 0.5 的步數）：[`table1.md`](table1.md)。

## 判讀
- 五個方法 1M 的值都在論文的 max(2 × 論文 SD, 0.10) 內：成立。
- 排名和論文相同：成立。

## 結論
重現成功。

## 限制
- RLPD 比論文早起來（到 0.5：0.30M vs 約 0.65M）。推測：我們每個方法都用 HER，論文沒有說 RLPD 有沒有用。見 `repro/fidelity-gaps.md`（G04、G09）。

原始資料：`runs/fix300/formal-seeds012-gpu1`、`runs/fix300/formal-seeds34-gpu0`。
