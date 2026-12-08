# Exp 2：讓線上老師執行部分動作

**問題**：訓練時讓不完美的老師代替學生執行一些動作，學生會不會學得更快？由 critic（Q）決定何時讓老師做，有沒有比隨機好？

## 結果（9 組 × 5 seeds × 1M 步）

![Exp 2](../assets/exp2/fig_exp2.png)

| 組別 | 整條曲線平均 | 到 50% | 到 90% | 1M 成功率 |
| --- | --- | --- | --- | --- |
| Random 50% | **0.832 ± 0.016** | 166k | **257k** | 0.992 ± 0.018 |
| Q-filter (soft, T=0.2) | 0.788 ± 0.028 | 200k | 329k | 0.992 ± 0.018 |
| Random 40% | 0.787 ± 0.027 | 207k | 339k | 0.984 ± 0.022 |
| Q-filter (hard) + live BC | 0.733 ± 0.049 | **115k** | 692k（4/5 seeds） | 0.920 ± 0.063 |
| Live Q-filter BC | 0.732 ± 0.040 | 119k | 668k（4/5 seeds） | 0.904 ± 0.054 |
| Random 30% | 0.706 ± 0.029 | 293k | 445k | 0.984 ± 0.022 |
| Random, hard's schedule | 0.606 ± 0.043 | 398k | 579k | 1.000 ± 0.000 |
| Q-filter (hard) | 0.587 ± 0.062 | 415k | 626k | 0.984 ± 0.022 |
| Learner only | 0.348 ± 0.058 | 691k | 910k（4/5 seeds） | 0.912 ± 0.087 |

1. **老師幫忙執行，大幅加快學習。** Random 50% 到 50% 成功率比 Learner only 快約 4 倍，5 個 seeds 都是。測過的 30–50% 中，老師比例越高越快。
2. **看不出用 Q 挑比隨機好。** 同 seed 的整條曲線平均差：soft − Random 40% = +0.001 ± 0.005；hard − 相同比例的隨機 = −0.019 ± 0.022。hard 較慢，主要是前 10 萬步老師只執行 16%。
3. **Q 用在執行還是模仿（plan 第 2 題）：各有好處。** 模仿起步快得多（119k 對 415k），整條曲線平均也較高（5/5 seeds）；但最後 5 次評估是 hard 較高（+0.051 ± 0.026，5/5 seeds）。
4. **模仿組後段進步慢。** 到 50% 最快，到 90% 卻比所有「老師執行、不模仿」的組慢。可能是持續模仿 54% 的老師拖住學生，這個原因還沒有直接驗證。
5. **模仿之外再加 hard 執行，沒有額外幫助**（+0.001 ± 0.022）。

完整數字、同 seed 比較和總覽圖：[assets/exp2/summary.md](../assets/exp2/summary.md)。「到 90%」標 4/5 的，平均只算有到的 seeds。

## 每一組對應到 research plan 的哪裡

| 組別 | 誰執行 | 模仿線上老師 | Research plan |
| --- | --- | --- | --- |
| Learner only | 學生 | 否 | 實驗 2，RL 對照組 |
| Q-filter (hard) | Q 高的那個 | 否 | 實驗 2，主要方法 |
| Live Q-filter BC | 學生 | 是 | 實驗 2，模仿對照組 |
| Q-filter (hard) + live BC | Q 高的那個 | 是 | 實驗 2，執行加模仿 |
| Random 30%／40% | 隨機 | 否 | 實驗 2，隨機對照（比例接近 hard／soft） |
| Random, hard's schedule | 隨機，每 1 萬步的老師比例照抄同 seed 的 hard | 否 | 實驗 2，隨機對照（時間也對齊） |
| Random 50% | 隨機 | 否 | Plan 沒有，試跑時最快所以保留 |
| Q-filter (soft, T=0.2) | 機率 = sigmoid(Q 差 / 0.2) | 否 | 實驗 3b，固定溫度對照組 |

實驗 3b 的主要方法（用距離調整溫度）還沒做。

## 設定

- FetchPush-v2、1 個環境、100 萬步、seeds 0–4，評估題目和 Exp 1、fix300 相同（`configs/exp2/`）。Plan 原本寫 PickAndPlace、400 萬步。
- 老師：`teachers/medium.npz`，SPReD-E 訓練 40 萬步的 actor，100 集成功率 54%。另附 weak（18%）和 strong（83%）。
- 學生：2 個 critic 的 Q-filter agent。每組的 critic 都用同樣的 100 條固定 demo（20%）訓練，也用它初始化 normalizer。
- 選執行時比較 min(Q1, Q2)，學生動作已含探索雜訊；只有實際執行的動作進 replay。
- 模仿組：每一步都問老師並存下答案，BC 目標是這些答案，不是固定 demo；λ2 = 1/128，filter 也用 min(Q1, Q2)。答案保留原本的目標，不做 HER。
- 評估時只有學生。

## 限制

- 只有一個任務和一個老師。老師本身另外花了 40 萬步訓練，比較樣本效率時要算進去。
- 線上老師（54%）比固定 demo（20%）強，不能直接和 Exp 1 比輸贏。
- T 和 λ2 沒有調過，也沒有跑「線上老師、不加 filter 的模仿」，所以不知道 Q-filter 對模仿本身有沒有幫助。
- 沒有直接量 critic 的排序準不準，第 2 點只代表對學習結果沒有幫助。
- 沒有測 50% 以上的老師比例。
- Q 評的是「這一步之後由學生接手」，可能低估需要連續多步的老師。

## 重跑

```bash
bash scripts/exp2_serial_batch.sh      # 前 6 組，30 次
bash scripts/exp2_followup_batch.sh    # 後 3 組，15 次，要等前一批跑完
python experiments/exp2_results.py     # 表格和圖
```
