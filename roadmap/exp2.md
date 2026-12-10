# Exp 2：讓線上老師執行部分動作

**問題**：訓練時讓不完美的老師代替學生執行一些動作，學生會不會學得更快？由 critic（Q）決定何時讓老師做，有沒有比隨機好？

## 結果：medium 老師（54%），11 組 × 5 seeds × 1M 步

![Exp 2](../assets/exp2/fig_exp2.png)

| 組別 | 整條曲線平均 | 到 50% | 到 90% | 1M 成功率 |
| --- | --- | --- | --- | --- |
| Random 70% | **0.845 ± 0.018** | 154k | **233k** | 1.000 ± 0.000 |
| Random 60% | 0.842 ± 0.012 | 154k | 248k | 0.992 ± 0.018 |
| Random 50% | 0.832 ± 0.016 | 166k | 257k | 0.992 ± 0.018 |
| Q-filter (soft, T=0.2) | 0.788 ± 0.028 | 200k | 329k | 0.992 ± 0.018 |
| Random 40% | 0.787 ± 0.027 | 207k | 339k | 0.984 ± 0.022 |
| Q-filter (hard) + live BC | 0.733 ± 0.049 | **115k** | 692k（4/5 seeds） | 0.920 ± 0.063 |
| Live Q-filter BC | 0.732 ± 0.040 | 119k | 668k（4/5 seeds） | 0.904 ± 0.054 |
| Random 30% | 0.706 ± 0.029 | 293k | 445k | 0.984 ± 0.022 |
| Random, hard's schedule | 0.606 ± 0.043 | 398k | 579k | 1.000 ± 0.000 |
| Q-filter (hard) | 0.587 ± 0.062 | 415k | 626k | 0.984 ± 0.022 |
| Learner only | 0.348 ± 0.058 | 691k | 910k（4/5 seeds） | 0.912 ± 0.087 |

1. **老師幫忙執行，大幅加快學習。** Random 50% 到 50% 成功率比 Learner only 快約 4 倍，5 個 seeds 都是。30% → 50% 明顯越來越快；**50% 之後幾乎不再進步**（60%、70% 都是 154k，整條曲線平均只比 50% 高約 0.01，最後成功率沒有差別）。
2. **看不出用 Q 挑比隨機好。** 同 seed 的整條曲線平均差：soft − Random 40% = +0.001 ± 0.005；hard − 相同比例的隨機 = −0.019 ± 0.022。hard 較慢，主要是前 10 萬步老師只執行 16%。
3. **Q 用在執行還是模仿（plan 第 2 題）：各有好處。** 模仿起步快得多（119k 對 415k），整條曲線平均也較高（5/5 seeds）；但最後 5 次評估是 hard 較高（+0.051 ± 0.026，5/5 seeds）。
4. **模仿組後段進步慢。** 到 50% 最快，到 90% 卻比所有「老師執行、不模仿」的組慢。可能是持續模仿 54% 的老師拖住學生，這個原因還沒有直接驗證。
5. **模仿之外再加 hard 執行，沒有額外幫助**（+0.001 ± 0.022）。

完整數字、同 seed 比較和總覽圖：[assets/exp2/summary.md](../assets/exp2/summary.md)。「到 90%」標 4/5 的，平均只算有到的 seeds。

## 結果：weak 老師（18%），8 組 × 5 seeds × 1M 步

換成成功率只有 18% 的老師（`teachers/weak.npz`），其他設定都一樣。Learner only 不用老師，所以沿用上面的結果。

![Exp 2 weak teacher](../assets/exp2_weak/fig_exp2.png)

| 組別 | 整條曲線平均 | 到 50% | 到 90% | 1M 成功率 | 老師比例（前 10 萬步／全部） |
| --- | --- | --- | --- | --- | --- |
| Random 70% | **0.798 ± 0.018** | **188k** | **304k** | 0.984 ± 0.022 | 70% / 70% |
| Random 60% | 0.791 ± 0.021 | 204k | 326k | 1.000 ± 0.000 | 60% / 60% |
| Random 50% | 0.768 ± 0.021 | 223k | 357k | 1.000 ± 0.000 | 50% / 50% |
| Random 40% | 0.716 ± 0.029 | 283k | 448k | 0.992 ± 0.018 | 40% / 40% |
| Q-filter (soft, T=0.2) | 0.708 ± 0.033 | 288k | 435k | 1.000 ± 0.000 | 39% / 35% |
| Random 30% | 0.638 ± 0.025 | 360k | 553k | 0.984 ± 0.022 | 30% / 30% |
| Q-filter (hard) | 0.569 ± 0.048 | 434k | 674k | 0.984 ± 0.022 | 16% / 29% |
| Learner only | 0.348 ± 0.058 | 691k | 910k（4/5 seeds） | 0.912 ± 0.087 | 0% / 0% |

6. **只有 18% 的老師，幫忙執行也很有用。** Random 50% 到 50% 成功率比 Learner only 快約 3 倍（223k 對 691k），只比 medium 老師慢約 1/3（166k）。學生最後都超過 98%，遠高於老師本身。
7. **弱老師時，比例越高越快，到 70% 都還在進步**（30% → 70%：360k → 188k）；medium 老師則在 50% 之後就飽和。
8. **弱老師時，Q 一樣沒有比隨機會挑。** soft − Random 40% = −0.008 ± 0.014（2/5 seeds 較好）；hard 仍然最慢，前 10 萬步老師只執行 16%。原本預期老師越弱，Q 越能擋掉壞動作，結果不成立。weak 沒有跑「照抄 hard 比例的隨機」，所以 hard 和 Random 30% 的比較只能參考。

完整數字：[assets/exp2_weak/summary.md](../assets/exp2_weak/summary.md)。

## 每一組對應到 research plan 的哪裡

| 組別 | 誰執行 | 模仿線上老師 | Research plan |
| --- | --- | --- | --- |
| Learner only | 學生 | 否 | 實驗 2，RL 對照組 |
| Q-filter (hard) | Q 高的那個 | 否 | 實驗 2，主要方法 |
| Live Q-filter BC | 學生 | 是 | 實驗 2，模仿對照組 |
| Q-filter (hard) + live BC | Q 高的那個 | 是 | 實驗 2，執行加模仿 |
| Random 30%／40% | 隨機 | 否 | 實驗 2，隨機對照（比例接近 hard／soft） |
| Random, hard's schedule | 隨機，每 1 萬步的老師比例照抄同 seed 的 hard | 否 | 實驗 2，隨機對照（時間也對齊） |
| Random 50%／60%／70% | 隨機 | 否 | Plan 沒有：看老師比例再提高會不會更快 |
| weak 老師的 8 組 | 同上 | 否 | Plan 沒有：換更弱的老師，結論會不會變 |
| Q-filter (soft, T=0.2) | 機率 = sigmoid(Q 差 / 0.2) | 否 | 實驗 3b，固定溫度對照組 |

實驗 3b 的主要方法（用距離調整溫度）還沒做。

## 方法（公式）

九組用同一個框架，只差兩個地方：**誰執行（$`z_t`$）**，以及**要不要模仿（$`\lambda_2`$）**。

### 1. 候選動作和 Q 差

輸入 $`x_t=(s_t,g)`$ 是狀態加目標。每一步有兩個候選動作：

```math
a_t^L=\mathrm{clip}\big(\pi_\phi(x_t)+\epsilon_t,\,-1,\,1\big),\quad \epsilon_t\sim\mathcal N(0,\,0.1^2 I)
\qquad\qquad
a_t^T=\pi_T(x_t)
```

$`a_t^L`$ 是學生的動作（含探索雜訊），$`a_t^T`$ 是老師的動作（老師固定不變）。Q 取兩個 critic 中較低的，Q 差是老師減學生：

```math
\hat Q(x,a)=\min\big(Q_1(x,a),\,Q_2(x,a)\big),
\qquad
\Delta_t=\hat Q(x_t,a_t^T)-\hat Q(x_t,a_t^L)
```

### 2. 誰執行

```math
a_t=z_t\,a_t^T+(1-z_t)\,a_t^L
```

$`z_t`$ 只會是 0 或 1：1 由老師執行，0 由學生執行。$`\mathrm{Bernoulli}(p)`$ 是用機率 $`p`$ 抽到 1。

| 組別 | $`z_t`$ | $`\lambda_2`$ | 實際老師比例（前 10 萬步／全部） |
| --- | --- | --- | --- |
| Learner only | $`0`$ | 0 | 0% / 0% |
| Random 30% | $`\mathrm{Bernoulli}(0.3)`$ | 0 | 30% / 30% |
| Random 40% | $`\mathrm{Bernoulli}(0.4)`$ | 0 | 40% / 40% |
| Random 50% | $`\mathrm{Bernoulli}(0.5)`$ | 0 | 50% / 50% |
| Q-filter (hard) | $`\mathbf 1[\Delta_t>0]`$ | 0 | 16% / 31% |
| Q-filter (soft, T=0.2) | $`\mathrm{Bernoulli}(\sigma(\Delta_t/0.2))`$ | 0 | 39% / 37% |
| Random, hard's schedule | $`\mathrm{Bernoulli}(p_k)`$ | 0 | 16% / 31% |
| Live Q-filter BC | $`0`$ | 1/128 | 0% / 0% |
| Q-filter (hard) + live BC | $`\mathbf 1[\Delta_t>0]`$ | 1/128 | 23% / 34% |

$`\sigma`$ 是 sigmoid。$`p_k`$ 是同一個 seed 的 hard 組在第 $`k`$ 個 1 萬步裡的老師比例，所以比例和 hard 一樣，但哪幾步由老師執行與 Q 無關：

```math
\sigma(u)=\frac{1}{1+e^{-u}},
\qquad
p_k=\frac{1}{10^4}\sum_{t\in B_k} z_t^{\mathrm{hard}}
```

（$`B_k`$ 是第 $`k`$ 個 1 萬步。）

### 3. Actor 和模仿 loss

```math
L_{\mathrm{actor}}=-\lambda_1\,\mathbb E_{x\sim\mathrm{replay}}\big[Q_1(x,\pi_\phi(x))\big]+\lambda_2\,L_{\mathrm{BC}},
\qquad \lambda_1=10^{-3}
```

模仿組每一步都問老師，並存下 $`(x_i,a_i^T)`$。每次更新 actor 時抽 $`N=128`$ 筆：

```math
L_{\mathrm{BC}}=\frac1N\sum_{i=1}^{N}\mathbf 1\big[\hat Q(x_i,a_i^T)>\hat Q(x_i,\pi_\phi(x_i))\big]\;\big\lVert \pi_\phi(x_i)-a_i^T\big\rVert^2
```

- 前面的指示函數就是 Q-filter：critic 認為老師較好才學。它不傳梯度。
- 平方誤差對 4 個動作維度**加總**，再除以全部 128 筆（不是只除以通過 filter 的）。
- 這裡的學生動作沒有加雜訊，和執行時的 $`a_t^L`$ 不同。
- 和 Exp 1 的差別：Exp 1 模仿固定 demo，filter 只比 $`Q_1`$。

### 4. Critic（九組都一樣）

```math
y=r+\gamma(1-d)\min_{j=1,2}Q_j'(x',\tilde a'),
\qquad
\tilde a'=\mathrm{clip}\big(\pi_\phi'(x')+\epsilon',\,-1,\,1\big),
\qquad \gamma=0.98
```

```math
L_Q=\sum_{j=1}^{2}\Big(\mathbb E_{\mathrm{replay}}\big[(Q_j(x,a)-y)^2\big]+\mathbb E_{\mathrm{demo}}\big[(Q_j(x,a)-y)^2\big]\Big)
```

- $`\epsilon'`$ 是 TD3 的目標雜訊：標準差 0.2，截在 ±0.5。$`Q'`$ 和 $`\pi'`$ 是 target network，Polyak 係數 0.005。$`d`$ 只看 terminated，時間到不算結束。
- 每次抽 replay 1024 筆、固定 demo 128 筆。
- Replay 存實際執行的 $`a_t`$ 和它的 HER 版本（final，每筆 1 個）。沒執行的動作沒有 reward，不會進 critic。
- Replay 超過 10,240 筆（含 HER，約 5 千步）後開始更新；每個 episode（50 步）結束時 critic 更新 2 次、actor 1 次。
- $`y`$ 用學生的 target policy，所以 $`\hat Q`$ 評的是「這一步做 $`a`$，之後都由學生接手」。

### 5. 公式對應的程式

| 內容 | 程式 |
| --- | --- |
| $`z_t`$、$`\Delta_t`$、$`p_k`$、老師答案的 buffer | `repro/execution.py` |
| $`L_{\mathrm{actor}}`$、$`L_{\mathrm{BC}}`$、$`L_Q`$ | `repro/agents/deterministic.py` |
| 老師 $`\pi_T`$ | `repro/teacher.py` |
| 學生動作、replay、HER、更新時機 | `repro/train.py` |
| weak 老師的組別、Random 60／70% | `scripts/exp2_more_batch.sh` |
| 所有數值 | `configs/exp2/serial.yaml`（不模仿）、`configs/exp2/serial-imitate.yaml`（模仿） |

## 設定

- FetchPush-v2、1 個環境、100 萬步、seeds 0–4，評估題目和 Exp 1、fix300 相同（`configs/exp2/`）。Plan 原本寫 PickAndPlace、400 萬步。
- 老師：`teachers/medium.npz`，SPReD-E 訓練 40 萬步的 actor，100 集成功率 54%。另附 weak（18%）和 strong（83%）。
- 學生：2 個 critic 的 Q-filter agent。每組的 critic 都用同樣的 100 條固定 demo（20%）訓練，也用它初始化 normalizer。
- 選執行時比較 min(Q1, Q2)，學生動作已含探索雜訊；只有實際執行的動作進 replay。
- 模仿組：每一步都問老師並存下答案，BC 目標是這些答案，不是固定 demo；λ2 = 1/128，filter 也用 min(Q1, Q2)。答案保留原本的目標，不做 HER。
- 評估時只有學生。

## 限制

- 只有一個任務；老師只測了 medium（54%）和 weak（18%）兩個，weak 只跑了部分組別。老師本身另外花了 40 萬步訓練，比較樣本效率時要算進去。
- 線上老師（54%）比固定 demo（20%）強，不能直接和 Exp 1 比輸贏。
- T 和 λ2 沒有調過，也沒有跑「線上老師、不加 filter 的模仿」，所以不知道 Q-filter 對模仿本身有沒有幫助。
- 沒有直接量 critic 的排序準不準，第 2 點只代表對學習結果沒有幫助。
- 老師比例只測到 70%。
- Q 評的是「這一步之後由學生接手」，可能低估需要連續多步的老師。

## 重跑

```bash
bash scripts/exp2_serial_batch.sh      # 前 6 組，30 次
bash scripts/exp2_followup_batch.sh    # 後 3 組，15 次，要等前一批跑完
bash scripts/exp2_more_batch.sh        # Random 60/70% 和 weak 老師，45 次
python experiments/exp2_results.py                 # medium 老師的表格和圖
python experiments/exp2_results.py --teacher weak  # weak 老師，寫到 assets/exp2_weak
```
