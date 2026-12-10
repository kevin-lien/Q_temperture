# Exp 3：自適應的老師執行比例（無 demo）

> 狀態：**已實作（branch `exp3_adaptive`），尚未跑**。numpy 部分的單元測試已通過；需要 PyTorch 的測試要在實驗機器上跑（見 §8）。

## 問題

Exp 2（無 demo）的結論：

- 隨機讓老師執行，比例越高學得越快，大約 60% 就飽和（Random 60% ≈ 70%）。
- 每一步各自用 Q 比較的 Q-filter（hard），沒有贏過隨機；soft 也只和相同比例的隨機差不多。
- 後期所有 Random 組都已經接近 1.0，這時老師繼續執行只是在浪費預算。

Exp 3 要回答：**讓老師比例隨學生進步自動下降，能不能**

- **(A) 相同老師預算下，學得比固定比例或固定排程更快？**
- **(B) 用更少的老師步數，達到 Random 60% 的表現？**

比較兩種自動調整方式：

1. **AEG-λ**：用「老師區塊 vs 學生區塊」的 advantage 梯度去學老師比例 λ。改編自 *Adaptive Expert Guidance for Efficient On-Policy RL*（arXiv 2610.06019）。
2. **EMA**：依「學生自己做的 episode 的成功率移動平均」，直接算出老師比例 p。

---

## 共同設定（所有組都一樣）

| 項目 | 設定 |
|---|---|
| 任務 | FetchPush-v2，單一環境（`num_envs = 1`），episode 固定 $`H = 50`$ 步 |
| 固定 demo | **不用**（`--no-fixed-demos`）：critic 只用線上 replay，normalizer 從 0 開始 |
| 老師 | 第一階段：`teachers/medium.npz`（SPReD-E 訓練 40 萬步，成功率 54%）；第二階段：`teachers/weak.npz`（18%） |
| 學生 | 2 個 critic 的 TD3 / Q-filter agent，$`\lambda_2 = 0`$（不模仿），設定檔 `configs/exp2/serial.yaml`；只有 A5 開模仿 |
| 訓練長度 | 54% 老師：50 萬步；18% 老師：100 萬步；Learner only 跑 100 萬步，兩個階段共用 |
| Seeds | 0–4 |
| 評估 | 每 5,000 步跑 25 個 episode，**只有學生**，用 deterministic actor |
| Replay | 只存**實際被執行**的動作，加上 HER（final，每筆 1 個） |
| 更新 | episode 結束時更新：critic 2 次、actor 1 次；replay 超過 10,240 筆才開始 |

---

## 符號表

| 符號 | 意義 | 值／範圍 |
|---|---|---|
| $`e`$ | episode 編號 | $`0, 1, 2, \dots`$ |
| $`t`$ | episode 內的步數 | $`0, \dots, H-1`$ |
| $`H`$ | episode 長度 | 50 |
| $`n`$ | 累計訓練步數（橫軸） | 0 到 50 萬或 100 萬 |
| $`s_t`$ | 環境狀態（observation，25 維） | |
| $`g`$ | 目標位置（desired goal，3 維） | |
| $`x_t`$ | 學生的輸入：$`(s_t, g)`$ 經學生的 normalizer 正規化 | |
| $`\pi_\phi`$ | 學生的 actor（參數 $`\phi`$） | |
| $`\pi_T`$ | 老師的 actor，固定不變，用老師自己的 normalizer | |
| $`a_t^L`$ | 學生提出的動作（含探索雜訊） | |
| $`a_t^T`$ | 老師提出的動作 | |
| $`a_t`$ | 實際執行的動作 | |
| $`z_t`$ | 這一步是否由老師執行 | $`\{0, 1\}`$ |
| $`r_t`$ | 獎勵：成功為 0，否則為 $`-1`$ | $`\{-1, 0\}`$ |
| $`\gamma`$ | 折扣 | 0.98 |
| $`Q_1, Q_2`$ | 學生的兩個 critic | |
| $`V(x)`$ | 學生在 $`x`$ 的價值估計（見 §1） | |
| $`N^T(n)`$ | 到第 $`n`$ 步為止，老師總共執行的步數（＝老師預算） | |
| **AEG-λ 專用** | | |
| $`k`$ | 區塊長度（步） | 10、25、50 |
| $`B`$ | 每個 episode 的區塊數，$`B = H/k`$ | 5、2、1 |
| $`j`$ | episode 內的區塊編號 | $`0, \dots, B-1`$ |
| $`b_j`$ | 區塊 $`j`$ 的第一步，$`b_j = jk`$ | |
| $`z_{e,j}`$ | episode $`e`$ 的區塊 $`j`$ 是否由老師執行 | $`\{0, 1\}`$ |
| $`\lambda`$ | 老師區塊的機率（老師比例） | $`[0, \lambda_{\max}]`$ |
| $`\lambda_0`$ | $`\lambda`$ 的初始值 | 0.5 |
| $`\lambda_{\max}`$ | $`\lambda`$ 的上限 | 0.7 |
| $`\hat A_{e,j}`$ | 區塊 advantage（見 §2.2） | |
| $`U`$ | 每次更新 $`\lambda`$ 用多少個 episode | 50（＝2,500 步） |
| $`\mathcal D`$ | 一次 $`\lambda`$ 更新用到的所有區塊 | $`|\mathcal D| = UB`$ |
| $`\sigma`$ | $`\mathcal D`$ 內 $`\hat A`$ 的樣本標準差 | |
| $`\eta`$ | $`\lambda`$ 的學習率 | 0.03 |
| $`c_E`$ | 使用老師的價格，以 $`\sigma`$ 為單位 | 0.3（A3 為 0） |
| $`c_I`$ | 老師區塊的模仿權重（只有 A5） | 1/128 |
| $`W`$ | 模仿用的最近老師資料視窗（episode 數，只有 A5） | 50 |
| **EMA 專用** | | |
| $`M`$ | 探測 episode 的間隔：每 $`M`$ 個 episode 有 1 個完全由學生執行 | 5 |
| $`\bar s_e`$ | 學生成功率的指數移動平均 | 初始為 0 |
| $`\alpha`$ | EMA 的更新率 | 0.02 |
| $`\mathrm{succ}_e`$ | episode $`e`$ 最後一步 `is_success` | $`\{0, 1\}`$ |
| $`p_e`$ | episode $`e`$ 中，每一步由老師執行的機率 | $`[0, 1]`$ |
| $`p_0`$ | 學生成功率為 0 時的老師比例 | 0.6（E4 為 0.8） |
| $`f(\cdot)`$ | 把成功率換成比例的函數 | 見 §3 |
| $`s_T`$ | 老師的成功率（事先用 100 個 episode 量好） | 0.54 / 0.18 |
| **對照組專用** | | |
| $`p_{\text{start}}`$ | 固定線性衰減的起始比例 | 0.6（C2）、0.5（C3） |
| $`T_d`$ | 固定線性衰減降到 0 的步數 | 依預算算出，見 §4 |

---

## 1. 共同框架

每一步都有兩個候選動作：

```math
a_t^L=\mathrm{clip}\big(\pi_\phi(x_t)+\epsilon_t,\,-1,\,1\big),\quad \epsilon_t\sim\mathcal N(0,\,0.1^2 I)
\qquad\qquad
a_t^T=\pi_T(s_t, g)
```

實際執行其中一個：

```math
a_t = z_t\,a_t^T + (1-z_t)\,a_t^L
```

- **只有 $`z_t = 1`$ 時才問老師。** 老師的詢問次數等於老師執行的步數 $`N^T`$。這點和 Exp 2 不同：Exp 2 為了記錄 Q 差，每一步都會問老師。
- 只有 $`a_t`$ 進 replay。各組的差別**只在 $`z_t`$ 怎麼決定**，A5 另外加了模仿。

老師預算：

```math
N^T(n)=\sum_{\text{前 } n \text{ 步}} z_t
```

學生價值（AEG-λ 用）：

```math
V(x)=\min_{m=1,2} Q_m\big(x,\ \pi_\phi(x)\big)
```

- 用的是當下的網路，不是 target network，學生動作也不加雜訊。
- 網路只在 episode 結束時更新，所以同一個 episode 內的 $`V`$ 都來自同一組網路。$`\hat A`$ 必須在**這個 episode 的更新之前**算。

---

## 2. AEG-λ（A1–A5）

### 2.1 誰執行：以區塊為單位

episode 切成 $`B = H/k`$ 個區塊。每個區塊開頭抽一次，與狀態無關：

```math
z_{e,j}\sim\mathrm{Bernoulli}(\lambda),
\qquad
z_t=z_{e,\lfloor t/k\rfloor}
```

同一個區塊內的 $`k`$ 步都由同一方執行。

### 2.2 區塊 advantage

```math
\hat A_{e,j}=\sum_{i=0}^{k-1}\gamma^{i}\,r_{b_j+i}\;+\;\gamma^{k}\,V\big(x_{b_j+k}\big)\;-\;V\big(x_{b_j}\big)
```

- 第一項是這個區塊實際拿到的折扣 reward，來自環境，不是 critic。
- 最後一個區塊的 $`x_{b_j+k} = x_H`$，也就是 episode 結束時的狀態。因為 episode 是時間到而截斷，不是真的結束，所以照樣 bootstrap。
- 因為 $`V`$ 是**學生**的價值，所以：
  - 學生區塊的 $`\hat A`$ 期望值約為 0；
  - 老師區塊的 $`\hat A`$ 代表「老師做 $`k`$ 步、之後交給學生」比學生自己做多賺多少。

### 2.3 更新 λ

每累積 $`U`$ 個 episode，就用這段時間的所有區塊 $`\mathcal D`$（共 $`UB`$ 個）更新一次：

```math
\sigma=\mathrm{std}\big(\{\hat A_{e,j}\}_{(e,j)\in\mathcal D}\big)
```

```math
\bar a_T=\frac{1}{|\mathcal D_T|}\sum_{(e,j)\in\mathcal D_T}\hat A_{e,j},
\qquad
\bar a_L=\frac{1}{|\mathcal D_L|}\sum_{(e,j)\in\mathcal D_L}\hat A_{e,j}
```

```math
G=\frac{\bar a_T-\bar a_L}{\sigma}\;-\;c_E
```

$`\mathcal D_T`$、$`\mathcal D_L`$ 是 $`\mathcal D`$ 裡老師區塊（$`z_{e,j}=1`$）和學生區塊（$`z_{e,j}=0`$）的集合。

- **$`\mathcal D_T`$ 是空的**（$`\lambda`$ 已經很小，這一批剛好沒抽到老師區塊）：令 $`G = -c_E`$，只剩價格，讓老師繼續退場。否則 $`\lambda`$ 會卡在略大於 0 的地方，很久才更新一次。
- **$`\mathcal D_L`$ 是空的，或 $`\sigma = 0`$**：這次不更新。因為 $`\lambda_{\max} = 0.7 < 1`$，實際上幾乎不會發生。

```math
\lambda\leftarrow\mathrm{clip}\big(\lambda+\eta\,G,\ 0,\ \lambda_{\max}\big)
```

- **怎麼讀 $`G`$：** 老師區塊的平均 advantage 比學生區塊高出超過 $`c_E\sigma`$ 時，$`\lambda`$ 上升；否則下降。
- **為什麼不用原論文的寫法：** 原論文用 score function 的形式 $`\frac{1}{|\mathcal D|}\sum \frac{z-\lambda}{\lambda(1-\lambda)}\hat A`$。因為 $`z`$ 與狀態無關，它的期望值也等於 $`\bar a_T-\bar a_L`$（原論文 Prop. 1）。但它要求 $`\hat A`$ 的平均接近 0，這在原論文成立（$`V`$ 是混合策略的價值），在這裡不成立（$`V`$ 是學生的價值，前期 critic 也還不準）。2 萬步短測試中，$`\hat A`$ 的平均約為 $`-14`$（$`\sigma \approx 7.6`$），原寫法的 $`G`$ 會跟著「這一批剛好抽到幾成老師區塊」大幅擺動：老師區塊佔 42% 時 $`G \approx 0.70`$，佔 51% 時 $`G \approx 0.02`$，佔 55% 時 $`G \approx -0.28`$。實際記錄到的是 $`0.019`$，但老師區塊其實明顯比較好（$`-12.0`$ 對 $`-16.8`$，差 $`0.63\sigma`$，應該讓 $`\lambda`$ 上升）。改用組平均相減後 $`G \approx 0.33`$，而且不受這個比例、也不受 $`\hat A`$ 整體偏移的影響。
- **暖身期不更新 $`\lambda`$。** critic 開始更新之前（replay 超過 10,240 筆，約 5,000 步），$`V`$ 是隨機初始化的網路，$`\hat A`$ 只是雜訊；這時若只剩價格項 $`-c_E`$ 在作用，$`\lambda`$ 會無緣無故往下掉。所以 critic 第一次更新之後，再收滿 $`U`$ 個 episode，才開始更新 $`\lambda`$；在那之前 $`\lambda = \lambda_0`$。
- **$`\lambda`$ 一旦變成 0 就固定在 0**，之後不再問老師。這時 $`(z-\lambda)/(\lambda(1-\lambda))`$ 沒有定義，而且原論文也是讓老師在 $`\lambda = 0`$ 時退場。
- $`\lambda`$ 每 2,500 步才更新一次，50 萬步一共大約 200 次。照這個尺度，如果 $`G \approx -c_E = -0.3`$，$`\lambda`$ 從 0.5 降到 0 大約需要 56 次更新，也就是 14 萬步。

### 2.4 和原論文的差別

| 項目 | 原論文 | Exp 3 |
|---|---|---|
| 學生演算法 | PPO（on-policy） | TD3（off-policy）。$`\lambda`$ 的梯度只和 $`z`$ 的抽樣有關，不受學生演算法影響 |
| $`V`$ | 混合策略的 value | 學生的 value，$`\min_m Q_m(x, \pi_\phi(x))`$ |
| 梯度估計 | score function：$`\frac{z-\lambda}{\lambda(1-\lambda)}\hat A`$ 的平均 | 老師、學生區塊的組平均相減 $`\bar a_T-\bar a_L`$（期望值相同，見 §2.3） |
| 梯度尺度 | $`\hat A`$ 不正規化，價格是 $`c_E\sigma`$ | 除以 $`\sigma`$，價格是 $`c_E`$。等價於把學習率除以 $`\sigma`$，讓 $`\eta`$ 不受 reward 尺度影響 |
| $`k`$ | 100（DMC 一個 episode 1000 步）／30（MiniGrid） | 10、25、50（一個 episode 50 步） |
| 老師的資料 | PPO 用不到，需要模仿項把它用回來 | 直接進 replay 訓練 critic 和 actor，所以主要版設 $`c_I = 0`$ |

### 2.5 A5：老師區塊的模仿

```math
L_{\text{actor}}=-\lambda_1\,\mathbb E_{x\sim\text{replay}}\big[Q_1(x,\pi_\phi(x))\big]\;+\;c_I\,\frac{1}{N_I}\sum_{i=1}^{N_I}\big\lVert\pi_\phi(x_i)-a_i^T\big\rVert^2
```

- $`(x_i, a_i^T)`$ 從 $`\mathcal F`$ 抽 $`N_I = 128`$ 筆。$`\mathcal F`$ 是**最近 $`W`$ 個 episode 中，老師實際執行過的步**（先進先出）。
- 原論文的模仿只用當下這一批資料，所以 $`\lambda \to 0`$ 時會自然消失。這裡用最近 $`W`$ 個 episode 的視窗來模擬同樣效果：老師不再執行後，$`\mathcal F`$ 會清空，模仿項變成 0。
- 不加 Q-filter，和原論文一致。平方誤差對 4 個動作維度加總。$`\lambda_1 = 10^{-3}`$，$`c_I = 1/128`$，和 Exp 2 的 $`\lambda_2`$ 一樣。

---

## 3. EMA（E1–E4）

### 3.1 探測 episode 和成功率

```math
\text{episode } e \text{ 是探測 episode} \iff e \bmod M = 0
```

探測 episode 整個由學生執行（$`z_t = 0`$）。**只有**探測 episode 會更新成功率：

```math
\bar s_{e}=(1-\alpha)\,\bar s_{e-1}+\alpha\cdot\mathrm{succ}_e,
\qquad \bar s_{-1}=0
```

非探測 episode 不更新，$`\bar s_e = \bar s_{e-1}`$。這裡不使用評估（eval）的結果，避免評估資料影響訓練。

### 3.2 老師比例

非探測 episode 中，每一步各自抽樣，方式和 Exp 2 的 Random 組相同：

```math
p_e=p_0\cdot f(\bar s_{e-1}),
\qquad
z_t\sim\mathrm{Bernoulli}(p_e)
```

| 組 | $`f(\bar s)`$ | 特性 |
|---|---|---|
| E1 線性（主要版） | $`1-\bar s`$ | 學生越好，老師越少 |
| E2 對照老師 | $`\mathrm{clip}\big((s_T-\bar s)/s_T,\ 0,\ 1\big)`$ | 學生追上老師的成功率就停 |
| E3 平方 | $`(1-\bar s)^2`$ | 中期就迅速放手 |
| E4 線性，$`p_0 = 0.8`$ | $`1-\bar s`$ | 看對 $`p_0`$ 是否敏感 |

因為有探測 episode，實際的老師比例最多是 $`(1-1/M)\,p_e`$。開頭時是 $`0.8 \times 0.6 = 0.48`$。

---

## 4. 對照組

| 組 | $`z_t`$ | 用途 |
|---|---|---|
| A0 Learner only | $`0`$ | 無 demo 的 RL 基準 |
| R10、R20、R30、R50、R60、R70 Random（新版程式） | $`\mathrm{Bernoulli}(p)`$，$`p \in \{0.1, 0.2, 0.3, 0.5, 0.6, 0.7\}`$，每步各自抽 | 固定比例；這 6 組構成隨機前緣（見 §6.1）。R10、R20 是新的比例：自適應組的總預算預計只有 10–25%，沒有它們，前緣就涵蓋不到自適應組 |
| Random 40%（Exp 2 舊版程式） | $`\mathrm{Bernoulli}(0.4)`$ | 只當參考，不放進前緣 |
| C1 區塊 Random 60% | $`z_{e,j}\sim\mathrm{Bernoulli}(0.6)`$，$`k = 25`$ | 區分「學到的 λ」和「改成區塊執行」各自的效果 |
| C2 固定線性衰減（每步） | $`\mathrm{Bernoulli}\big(p(n)\big)`$ | 和 E1 預算相同的固定時間表 |
| C3 固定線性衰減（區塊，$`k = 25`$） | $`z_{e,j}\sim\mathrm{Bernoulli}\big(\lambda(n)\big)`$ | 和 A1 預算相同的固定時間表（也是原論文的 Linear λ 基準） |

固定線性衰減：

```math
p(n)=p_{\text{start}}\cdot\max\!\Big(0,\ 1-\frac{n}{T_d}\Big)
```

它的總預算是 $`N^T \approx p_{\text{start}}\,T_d/2`$。所以用「要對齊的那一組在 5 個 seed 上的平均總老師步數」$`\bar N^T`$ 反推：

```math
T_d=\frac{2\,\bar N^T}{p_{\text{start}}}
```

C2 用 $`p_{\text{start}} = 0.6`$ 對齊 E1，C3 用 $`p_{\text{start}} = \lambda_0 = 0.5`$ 對齊 A1。**所以 C2、C3 必須等 E1、A1 跑完才能開始**，放在第三批。如果算出來 $`T_d`$ 超過訓練長度，就改成把 $`p_{\text{start}}`$ 降下來，讓 $`T_d`$ 等於訓練長度。

---

## 5. 組別與執行順序

### 為什麼 Random 組要用新版程式重跑

Exp 2 的 Random 30–70% 是用舊版程式跑的。依程式邏輯，新版在 Random 模式下的訓練應該完全相同：

- 老師的 `query` 是純 numpy 計算，不更新老師的 normalizer，也不用亂數；
- `min_q` 只做 critic forward，不改網路、不用亂數；
- 抽 $`z_t`$ 用的是 selector 自己的亂數。

但設定檔是 `deterministic_torch_algorithms: false`，GPU 運算每次可能有極小差異，所以無法用逐筆比對來證明新舊結果相同。為了讓主要比較（隨機前緣）的每一個點都來自同一版程式，**R10–R70 全部用新版程式重跑**。舊的 Random 40% 只當參考。

另外加一個單元測試：同一個 seed 下，新版 Random 模式抽出的 $`z_t`$ 序列要和舊版 selector 完全相同。

### 第一階段：54% 老師，50 萬步，5 seeds

每個啟動器最多同時跑 8 個 worker，每張 GPU 各有一個鎖，所以兩張 GPU 可以同時各跑一批（共 16 個 worker，約為 CPU 的上限）。**第一批和第二批可以同時開**（GPU 0、GPU 1），第三批要等第一批跑完。

**第一批（8 組）**：隨機前緣加上兩個主要方法，跑完就能回答 Q1。

| 代號 | 組 | 設定 |
|---|---|---|
| R10 | Random 10% | 每步各自抽 |
| R20 | Random 20% | 每步各自抽 |
| R30 | Random 30% | 每步各自抽 |
| R50 | Random 50% | 每步各自抽 |
| R60 | Random 60% | 每步各自抽 |
| R70 | Random 70% | 每步各自抽 |
| A1 | AEG-λ（主要版） | $`k = 25`$、$`c_E = 0.3`$、$`c_I = 0`$、$`\lambda_0 = 0.5`$、$`\lambda_{\max} = 0.7`$ |
| E1 | EMA 線性（主要版） | $`p_0 = 0.6`$ |

**第二批（8 組）**：基準和 ablation。

| 代號 | 組 | 設定 |
|---|---|---|
| A0 | Learner only | 跑 100 萬步 |
| A2 | AEG-λ | $`k = 50`$，其餘同 A1 |
| A3 | AEG-λ，不收價格 | 同 A1，$`c_E = 0`$ |
| A4 | AEG-λ | $`k = 10`$，其餘同 A1 |
| C1 | 區塊 Random 60% | $`k = 25`$ |
| E2 | EMA 對照老師 | $`p_0 = 0.6`$、$`s_T = 0.54`$ |
| E3 | EMA 平方 | $`p_0 = 0.6`$ |
| E4 | EMA 線性 | $`p_0 = 0.8`$ |

**第三批（3 組）**：需要第一批結果才能設定的對照組，以及模仿版。

| 代號 | 組 | 設定 |
|---|---|---|
| A5 | AEG-λ ＋ 模仿 | 同 A1，加 $`c_I = 1/128`$、$`W = 50`$ |
| C2 | 固定線性衰減（每步） | $`p_{\text{start}} = 0.6`$，$`T_d`$ 依 E1 預算算出 |
| C3 | 固定線性衰減（區塊） | $`p_{\text{start}} = 0.5`$、$`k = 25`$，$`T_d`$ 依 A1 預算算出 |

### 第二階段：18% 老師，100 萬步，5 seeds（參數完全不變）

R10、R20、R30、R50、R60、R70（新版程式重跑，理由同上）、A1、E1、E2（$`s_T = 0.18`$）、C1，加上第一階段表現最好的另一組，共 11 組。A0 直接沿用第一階段的 100 萬步結果，因為 Learner only 和老師無關。Exp 2 無 demo 弱老師的舊結果只當參考。

### 運算量

| 批次 | 組數 | 次數 | 步數 |
|---|---|---|---|
| 第一階段第一批 | 8 | 40 | 40 × 50 萬 |
| 第一階段第二批 | 8 | 40 | 35 × 50 萬 + 5 × 100 萬 |
| 第一階段第三批 | 3 | 15 | 15 × 50 萬 |
| 第二階段 | 11 | 55 | 55 × 100 萬 |
| **合計** | | **150** | **9,250 萬步** |

第二階段是第一階段的兩倍多。如果時間不夠，第二階段可以先只跑 R10、R30、R60、A1、E1、C1 這 6 組。

---

## 6. 要回答的問題與判讀方式

### 6.1 主要比較：預算對表現的前緣（frontier）

只拿單一 Random 組比較並不公平：Random 組在學生學會之後還一直用老師，總預算 $`N^T`$ 被後期浪費的部分灌大了。所以主要比較改成：

1. 每一組算兩種預算：**總老師步數** $`N^T_{\text{end}}`$，以及**到 90% 時已用掉的老師步數** $`N^T_{90}`$（見 §6.3）。
2. 把新版程式跑的 Random 10%、20%、30%、50%、60%、70% 這 6 組畫成「$`x`$ 軸 $`N^T_{90}`$、$`y`$ 軸到 90% 的步數」的點，連成**隨機前緣**。
3. 自適應組如果落在前緣的**左下方**（花一樣多老師、更快到 90%；或一樣快、花更少老師），才算贏過「調好比例的隨機」。

這樣也同時涵蓋了 (A) 和 (B) 兩個問題。

### 6.2 各個問題

所有比較都用**同 seed 配對**，回報平均差和 95% 信賴區間（$`t`$ 分布，自由度 4），以及「幾個 seed 較好」。

| # | 問題 | 比較 | 判讀 |
|---|---|---|---|
| **Q1（主要）** | 自適應能否贏過隨機前緣？ | A1、E1 的點 vs 隨機前緣 | 5 個 seed 的點平均落在前緣左下方，且到 90% 步數的差距超過 Random 組 seed 間的標準差 |
| **Q2（主要）** | 相同預算下，自適應贏固定時間表嗎？ | A1 − C3、E1 − C2 | 整條曲線平均差的 95% 信賴區間不含 0 |
| Q3 | 改成區塊執行本身有沒有影響？ | C1 − R60（兩組都是新版程式） | 同 Q2 |
| Q4 | 價格必要嗎？ | A3 vs A1 | A3 的 $`\lambda`$ 是否降不到 0；兩組的 $`N^T`$ 和曲線差多少 |
| Q5 | 區塊長度 | A4、A1、A2 | 曲線平均、$`N^T`$、$`\lambda`$ 的變化 |
| Q6 | 梯度版 vs 啟發式 | A1 vs E1 | 兩者在前緣圖上的位置 |
| Q7 | 老師區塊的模仿有沒有幫助？ | A5 − A1 | 同 Q2 |
| Q8 | 會不會依老師好壞調整退場速度？ | 第一、二階段的 A1、E1 | $`\lambda`$（$`p`$）降到 0 的步數；弱老師是否太早被撤掉，以致落在弱老師隨機前緣的右上方 |

只有 Q1、Q2 是主要問題，事先定好判讀方式。Q3–Q8 是探索性分析，不做「有沒有顯著」的結論。

**關於 5 個 seed 的統計力**：5 個配對 seed 中，「5/5 較好」在符號檢定下的單尾 $`p \approx 0.031`$，「4/5」只有 $`p \approx 0.19`$。所以「4/5 個 seed 較好」只能當作趨勢，不能當作證據。

### 6.3 指標定義

令 $`y_i`$ 為第 $`i`$ 次評估的成功率（每 5,000 步一次，$`i = 1, \dots, I`$），$`\tilde y_i`$ 為最近 5 次的平均，$`n_i = 5000\,i`$ 為第 $`i`$ 次評估時的訓練步數。

```math
\text{整條曲線平均}=\frac1I\sum_{i=1}^{I}y_i
```

```math
i_x=\min\{\,i:\ \tilde y_i\ge x\,\},
\qquad
\text{到 }x\text{ 的步數}=n_{i_x},
\qquad x\in\{0.5,\ 0.9\}
```

```math
N^T_{\text{end}}=N^T(n_{\text{end}}),
\qquad
N^T_{x}=N^T\big(n_{i_x}\big)
```

- **沒有到達 $`x`$ 的 seed**：到 $`x`$ 的步數記為訓練長度（50 萬或 100 萬），$`N^T_x`$ 記為 $`N^T_{\text{end}}`$，並另外標出「幾個 seed 到達」。不能像 Exp 2 那樣只平均有到達的 seed，那會讓慢的組看起來比較快。
- 每一組都畫兩張曲線圖：成功率對**訓練步數**，以及成功率對**老師累計步數** $`N^T`$。
- 50 萬步和 100 萬步的「整條曲線平均」不能互相比較。

---

## 7. 記錄的欄位（每 1,000 步）

| 欄位 | 內容 | 哪些組 |
|---|---|---|
| `exec/teacher_fraction` | 最近一段時間的 $`z_t`$ 平均 | 全部 |
| `exec/teacher_steps_total` | $`N^T`$ | 全部 |
| `exec/lambda` | 目前的 $`\lambda`$ | A、C3 |
| `exec/lambda_grad` | 最近一次的 $`G`$ | A |
| `exec/lambda_updates` | $`\lambda`$ 已更新的次數 | A |
| `exec/adv_teacher_mean`、`exec/adv_learner_mean` | $`\bar a_T`$、$`\bar a_L`$（未除以 $`\sigma`$） | A |
| `exec/adv_std` | $`\sigma`$ | A |
| `exec/p` | 目前的 $`p_e`$ | E、C2 |
| `exec/student_success_ema` | $`\bar s_e`$ | E |
| `exec/probe_episodes` | 探測 episode 的累計數量 | E |

---

## 8. 實作與執行方式

### 8.1 改了哪些檔案

| 檔案 | 內容 |
|---|---|
| `repro/execution.py` | 新增 `block_random`、`linear`、`aeg`、`ema` 四種模式（`ADAPTIVE_MODES`），只在 $`z_t = 1`$ 時問老師；`random` 模式加上 `lazy=True` 選項（抽樣不變，只在執行時問老師）；新增 `end_episode(...)` 更新 $`\hat A`$、$`\lambda`$、$`\bar s`$；新增 `block_advantages`（§2.2 的 $`\hat A`$）、`aeg_gradient`（§2.3 的 $`G`$）、`ema_factor`（§3.2 的 $`f`$）、`RecentLabels`（§2.5 的 $`\mathcal F`$） |
| `repro/train.py` | 每個 episode 記下 $`r_t`$；episode 結束時，**在 `agent.update` 之前**呼叫 `selector.end_episode`，傳入 $`x_0, \dots, x_H`$（原始 observation）、goal、$`r_0, \dots, r_{H-1}`$、`is_success` |
| `repro/agents/deterministic.py` | 新增 `value(x)` $`= \min_m Q_m(x, \pi_\phi(x))`$；`RecentLabels.q_filter = False` 時模仿不經 Q-filter；視窗是空的時候只有 RL 項 |
| `repro/run_exp2.py` | 新增參數（見下表）；Exp 3 的模式只能用單一環境（serial） |
| `experiments/exp3_adaptive.py` | 啟動器：§5 的每一組、三批、兩個老師；C2、C3 的 $`T_d`$ 自動從 E1、A1 的結果算出並記在 `campaign-*.json` |
| `experiments/exp3_results.py` | §6 的表格、隨機前緣、同 seed 比較與三張圖 |
| `scripts/run_exp3.sh` | 和 `run_exp2_nodemo.sh` 一樣的環境設定，改成執行 `exp3_adaptive.py` |
| `repro/test_execution.py` | 新增 `AdaptiveTests`（§8.3） |

### 8.2 參數對照

| 參數 | 符號 | 預設 |
|---|---|---|
| `--block-size` | $`k`$ | 無（`aeg`、`block_random` 必填） |
| `--lambda0`、`--lambda-max` | $`\lambda_0`$、$`\lambda_{\max}`$ | 0.5、0.7 |
| `--lambda-lr` | $`\eta`$ | 0.03 |
| `--price` | $`c_E`$ | 0.3 |
| `--update-episodes` | $`U`$ | 50 |
| `--probe-every` | $`M`$ | 5 |
| `--ema-alpha` | $`\alpha`$ | 0.02 |
| `--p0` | $`p_0`$ | 0.6 |
| `--ema-form` | $`f`$ | `linear`（另有 `square`、`teacher`） |
| `--teacher-success` | $`s_T`$ | 啟動器自動填：medium 0.54、weak 0.18 |
| `--probability`、`--decay-steps` | $`p_{\text{start}}`$（或固定比例 $`p`$）、$`T_d`$ | |
| `--imitate`、`--imitation-window` | A5 的模仿、$`W`$ | 關、50 |
| `--lazy-teacher` | Random 組只在執行時問老師 | 關 |

$`\gamma`$ 直接讀設定檔的 `target.gamma`（0.98）。

### 8.3 單元測試（`python -m unittest repro.test_execution`）

1. 同一個區塊內 $`z_t`$ 不變；$`k = 50`$ 時一個 episode 只抽一次，比例接近 $`p`$。
2. 所有新模式的老師詢問次數都等於 $`N^T`$。
3. `lazy` 的 Random 和舊版 Random 在同一個 seed 下，執行老師的步完全相同。
4. $`\hat A`$ 公式和手算一致；episode 長度不是 $`k`$ 的倍數時報錯。
5. $`G`$ 的正負號正確；價格讓 $`G`$ 剛好減少 $`c_E`$；$`\sigma = 0`$ 時不更新。
6. 老師區塊較好時 $`\lambda`$ 升到 $`\lambda_{\max}`$；較差時降到 0 並停住，之後不再問老師。
7. critic 尚未更新前 $`\lambda`$ 不動；兩邊一樣好時，價格讓 $`\lambda`$ 下降。
8. 探測 episode 不問老師，只有它們會改變 $`\bar s`$；三種 $`f`$ 的數值正確；$`p`$ 隨 $`\bar s`$ 改變。
9. 線性衰減的比例正確，$`T_d`$ 之後不再用老師。
10. `RecentLabels` 只保留最近 $`W`$ 個 episode。
11. （需要 PyTorch）`value()` 等於 $`\min_m Q_m(x,\pi_\phi(x))`$；A5 視窗空時 BC 為 0，有資料時不經 Q-filter。

需要 PyTorch 的測試（第 11 項，以及原本的 agent 測試）在沒有 PyTorch 的環境會自動跳過，**開跑前要在實驗機器上跑一次**。

### 8.4 執行步驟

```bash
python -m unittest repro.test_execution                                  # 1. 實驗機器上，全部通過
scripts/run_exp3.sh --teacher teachers/medium.npz --arms R60,A1,E1 \
    --seeds 0 --stage short --run-root /tmp/exp3-short                    # 2. 2 萬步檢查 λ、p、N^T 的記錄
LAB_GPU_INDEX=0 scripts/run_exp3.sh --teacher teachers/medium.npz --batch 1   # 3. 第一批（GPU 0）
LAB_GPU_INDEX=1 scripts/run_exp3.sh --teacher teachers/medium.npz --batch 2   # 4. 第二批（GPU 1，可同時）
scripts/run_exp3.sh --teacher teachers/medium.npz --batch 3               # 5. 第三批（自動對齊 C2、C3 的預算）
python experiments/exp3_results.py --root $SPRED_OUTPUT_ROOT/exp3-medium --out assets/exp3/medium
scripts/run_exp3.sh --teacher teachers/weak.npz --batch 1                 # 6. 第二階段
scripts/run_exp3.sh --teacher teachers/weak.npz --batch 2 # 加上 --arms 指定第一階段最好的另一組另外跑
python experiments/exp3_results.py --root $SPRED_OUTPUT_ROOT/exp3-weak --out assets/exp3/weak \
    --learner-root $SPRED_OUTPUT_ROOT/exp3-medium --steps 1000000
```

長時間的批次在 server 上用 `nohup ... > ~/xxx.log 2>&1 &` 執行。每次啟動前加 `--validate-only` 可以只列出各組的參數、不開始訓練。用 `LAB_GPU_INDEX=1` 指定 GPU，和 Exp 2 一樣。

---

### 8.5 2 萬步短測試紀錄（2026-12-10，GPU 0，seed 0）

| 組 | 老師比例 | $`N^T`$ | 老師詢問次數 | 其他 |
|---|---|---|---|---|
| R60 | 0.601 | 12,024 | 12,024 | |
| A1 | 0.520 | 10,400 | 10,400 | $`\lambda = 0.470`$，更新 5 次；$`\bar a_T = -12.04`$、$`\bar a_L = -16.78`$、$`\sigma = 7.58`$；舊寫法 $`G = 0.019`$ |
| E1 | 0.476 | 9,523 | 9,523 | $`p = 0.478`$（含探測 episode 的平均）、$`\bar s = 0.005`$、探測 episode 80 個 |

- 三組的老師詢問次數都等於 $`N^T`$；R60 的比例符合 0.6；E1 的 $`p`$ 符合 $`0.6\times(1-\bar s)\times(1-1/M)\approx 0.478`$。
- A1 的 $`\lambda`$ 更新了 5 次，符合暖身規則（critic 約在第 5,100 步開始更新，之後每 50 個 episode 更新一次）。
- 發現 score function 形式的 $`G`$ 不穩定，已改成組平均相減（§2.3）。改完後重跑 A1 短測試：$`\bar a_T = -11.66`$、$`\bar a_L = -16.66`$、$`\sigma = 7.72`$，$`G = 0.349`$，$`\lambda`$ 升到 0.516，方向正確。

### 8.6 第一次正式開跑中止（2026-12-10 21:12）

- 第一階段第一批、第二批 20:53 開跑。A4（$`k = 10`$）seed 0 在 21.6 萬步出錯：$`\lambda`$ 已經很小，一批 250 個區塊裡沒有抽到任何老師區塊，`exec/adv_teacher_mean` 和 `exec/lambda_grad` 被記成 NaN，而 `metrics.jsonl` 是嚴格 JSON，不接受 NaN，所以整個 run 停止。其他 AEG 組在 $`\lambda`$ 變小時也會遇到同樣問題。
- 修正：(1) 記錄裡只放有限的數字；(2) 沒有老師區塊時 $`G = -c_E`$（§2.3）。新增單元測試重現這個情況。
- 為了讓所有 run 用同一版程式，兩批都停掉、舊結果移到 `artifacts/exp3-medium-aborted-20261210`，改完後從頭重跑。

---

## 9. 限制

- AEG-λ 的參數（$`\lambda_0`$、$`\lambda_{\max}`$、$`\eta`$、$`c_E`$）直接沿用原論文，沒有調過；而且 $`\eta`$ 因為改成以 $`\sigma`$ 正規化，意義和原論文不完全相同。
- $`V`$ 是學生的價值，不是原論文的混合策略價值，前期 critic 不準時 $`\hat A`$ 會有偏差。$`k`$ 越大，區塊內真實 reward 的比重越高，但即使 $`k = 50`$，結尾的 bootstrap 權重仍有 $`\gamma^{50} = 0.98^{50} \approx 0.36`$，不能說完全不依賴 critic。老師區塊常常結束在學生沒去過的狀態，那裡 $`V`$ 的外插誤差可能特別大。
- $`\lambda`$ 優化的是「混合策略的 return」，不是「學生學得多快」。學生超過老師後老師就會被撤掉，但 Exp 2 顯示老師在那之後可能仍然有幫助（Q8 會檢驗）。
- 只有一個任務。老師本身另外花了 40 萬步訓練，比較樣本效率時要算進去。
- 原論文在 OpenReview 上已撤稿；我們之前在 CartpoleBalanceSparse 重現時，結果比 PPO 差。所以這裡只借用它的 λ 調整機制。
- **EMA 的 $`p_0 = 0.6`$ 是從同一個任務、同一個老師的 Exp 2 結果挑出來的**（60% 飽和），等於在測試資料上調過一次參數；第二階段換成 18% 老師、參數不變，就是用來檢查這一點。
- **E2 用到額外資訊 $`s_T`$**：量老師成功率要另外跑 100 個老師 episode（5,000 次老師詢問），其他組沒有用到這個資訊，這部分不算在 $`N^T`$ 裡，報告要註明。
- **C2、C3 的預算是從 E1、A1 的結果反推的**，等於事先告訴固定時間表「正確的預算」。這對對照組有利，所以如果自適應組在 Q2 仍然贏，結論會更可靠；如果輸了，要記得這個比較本來就偏向對照組。
- **同 seed 配對的效果有限**：各組從第一步開始執行的動作就不同，軌跡馬上分岔，同一個 seed 實際上只共用網路初始化和評估題目。所以配對能減少的變異不多，95% 信賴區間會比較寬。
