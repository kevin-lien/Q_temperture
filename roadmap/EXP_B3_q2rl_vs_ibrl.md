# EXP_B3 Q2RL 對 IBRL：StackCube 比較

2026-12-14 開跑前訂定（第一版）；同日第二版：使用者同意 §9 全部照建議做，程式寫好並通過 CPU 測試，實驗已排進 GPU 1 的佇列，排在 EXP_B2 後面（§10）。

## 0. 來源

- 論文：Dodeja et al., *When Life Gives You BC, Make Q-functions: Extracting Q-values from Behavior Cloning for On-Robot Reinforcement Learning*（Q2RL），RSS 2026。
  - `docs/Q2RL_p153.pdf` 是會議版，只有 10 頁，**沒有 appendix**。
  - 完整版是 arXiv 2605.05172（18 頁，含 Appendix A–D），存成 `docs/Q2RL2605.05172.pdf`，文字版是 `docs/Q2RL2605.05172.txt`。
  - 下文「Eq. x / Table x / App. x」指 arXiv 版的編號。
- 官方程式：github.com/rai-opensource/q2rl，commit `d565ab0`（2026-09-08），以 JAX 寫成。下文「程式」指這份程式：
  - Q2RL：`backend/agents/q2rl_robosuite.py`、`main/q2rl/q2rl_robosuite.py`
  - IBRL 基線：`backend/agents/ibrl_state.py`、`main/ibrl/ibrl_robosuite.py`
  - 超參數：`experiments/configs/train_config.py`（`robosuite_q2rl`、`robosuite_ibrl`）、`experiments/scripts/robosuite-state/{can,square}-state/*.sh`
- 論文的 BC 檢查點：Hugging Face `theaiinstitute/gmm_robomimic_can_state`。從裡面讀出了 BC 的訓練設定（§4.1）。

## 1. 問題與假設

Q2RL 分兩個階段：
1. **Q-Estimation**：先讓 BC 跑 N 回合。假設 BC 是 Boltzmann 策略，可以從 BC 的 log π 和 entropy 推出 BC 的 Q（Eq. 6）：

   Q̂_BC(s, a) = V_BC(s) + α log π_BC(a|s) + α H[π_BC(·|s)]

   其中 V_BC 用 Monte Carlo 回報擬合。接著用 Q̂_BC 初始化 RL 的 critic，RL 的 actor 也先用 BC 預訓練。
2. **Q-Gating**：online 時每一步各取一個 BC 動作和一個 RL 動作。BC 動作用**凍結的** Q̂_BC 打分，RL 動作用正在學習的 Q_RL 打分，執行分數高的那個（Eq. 10）。

IBRL 的做法不同：
- critic 從頭隨機初始化，BC 和 RL 兩個候選用**同一個**正在學的 critic 比較。
- TD target 也在 s′ 比較 BC 和 RL 的動作（bootstrap）。

論文的主張（Fig. 4a、Fig. 5、Table III，robomimic state、with data）：
- Q2RL 一開始 online 就有接近 BC 的成功率，而且更早超過 BC。
- IBRL 一開始幾乎是 0，要比較多的互動才追上來。

本實驗要回答：**在我們的 StackCube（state、sparse、200 demos）上，Q2RL 是否比 IBRL 起步好、更快達到 BC 的水準，而且最後不比 IBRL 差？**

## 2. 組別

| 組 | 名稱 | 角色 | 說明 |
|---|---|---|---|
| A | `ibrl` | 對照組 | IBRL，照 Q2RL 官方程式裡的 IBRL 基線，在同一個 SAC-REDQ 框架下實作 |
| B | `q2rl` | 實驗組 | Q2RL，照論文 appendix 和官方程式 |

兩組各跑 seeds 0、1、2，共 6 個 run。

## 3. 操作變因：A、B 兩組只差這些（都屬於「方法本身」）

| # | 元件 | IBRL（A） | Q2RL（B） | 出處 |
|---|---|---|---|---|
| M1 | online 前的 Q-Estimation | 無 | 有，見下面 M1 的說明 | §IV-A、Table II、程式 |
| M2 | 選擇執行哪個動作（gating） | 兩個候選都用**同一個 target critic** 打分：從 10 個 Q 隨機取 2 個取 min。訓練時用 soft 規則：softmax(β·[Q_RL, Q_BC]) 抽樣，β = 10。評估時用 hard 規則：取大的，10 個 Q 取 min | BC 用凍結的 Q̂_BC = V(s) + log π_BC(a_BC\|s) + H 打分；RL 用目前的 Q_RL(s, a_RL)，10 個 Q 取 min。一律用 hard 規則，訓練和評估都一樣（Eq. 10） | 程式 |
| M3 | TD target 在 s′ 用的動作 | 用 soft 規則在 π_RL(s′) 的樣本和 a_BC(s′) 之間選（IBRL 的 bootstrap） | 只用 π_RL(s′) 的樣本（一般的 SAC/REDQ target） | 程式 |
| M4 | actor loss | −min₁₀ Q(s, ã)，ã ~ π_RL | (1−w)·(−min₁₀ Q(s, ã)) + w·(−log π_RL(clip(a_BC, ±0.99)\|s))，w = 0.3 | §IV-C、Table I、程式 |
| M5 | 訓練時 RL 自己的動作 | 從 π_RL 抽樣 | 取 π_RL 的 mode，訓練時沒有探索雜訊（App. B-B2：「in simulation we evaluate RL actions using the mode」） | 程式 |
| M6 | 網路與學習率 | actor、critic 都是 [1024, 1024]，tanh、LayerNorm，actor 有 dropout 0.5，lr 1e-4 | actor、critic、V 都是 [512, 512, 512]，ReLU、LayerNorm，lr 3e-4 | Table II；App. B 寫明「IBRL 用其論文自己的超參數」；程式的 `robosuite_ibrl` 和 `robosuite_q2rl` |

M6 要使用者決定，見 §9 的 D2：論文是讓兩個方法各用自己的網路設定。

**M1 Q-Estimation 的細節（B 組）**：
1. 用 BC 跑 100 回合（Table II：robomimic 是 100）。每一步存 (s, a_BC, r, mask, log π_BC(a_BC|s), H[π_BC(·|s)])。這些步數**計入**環境步數的預算。
2. 每回合算 MC return-to-go（γ = 0.99），照程式的 `calc_return_to_go`：
   - 整回合都是 −1（失敗）時，每一步的回報都設成 −1/(1−γ) = −100。
   - 否則用 mask 截斷，再做折扣累加。
3. 用 rollout 的資料做 20,000 次更新（Table II：Lift、Can 是 20k，Square 是 50k），batch 256，每次同時更新三樣：
   - critic 的 10 個 Q 都回歸到 target = MC + log π_BC + H（α = 1，§IV-C）。target critic 每次以 τ 跟著更新。
   - V 回歸到 MC。之後 V 凍結，作為 Q̂_BC 的一部分。
   - actor 用 rollout 動作的 NLL 做 BC 預訓練。
4. 接著進入 online。Q_RL 就是這個 critic，繼續學。rollout 的資料只用在 Q-Estimation，不放進 online 的 replay（照程式）。

## 4. 實作細節

### 4.1 共用的 BC 老師：BC-RNN-GMM（兩組用同一個 checkpoint）

Q2RL 需要 BC 給出 log π(a|s) 和 entropy，所以 BC 必須是有明確機率分布的策略。論文在模擬實驗用 robomimic 的 GMM-RNN。

EXP_B2 正在訓練的 flow-matching BC **不能用**，原因有兩個：
- flow BC 沒有可以直接算的 log π 和 H。論文 §VI 明寫 diffusion/flow 是 future work。
- 它一次輸出 20 步的 chunk，第一個動作的邊際機率算不出來。

所以 EXP_B3 另外訓練一個 GMM BC，A、B 兩組共用（見 §9 的 D1）。設定照論文 Can-State 檢查點裡的 robomimic config：

| 項目 | 設定 | 出處 |
|---|---|---|
| 架構 | LSTM 2 層 × 400 → 線性 GMM head（actor_layer_dims = []） | 檢查點 config |
| GMM | 5 個 mode，min_std 1e-4，std 用 softplus，不用 tanh | 檢查點 config |
| 序列 | seq_length 10（不足時補齊），RNN 的 hidden state 每 10 步重設一次（rnn horizon 10） | 檢查點 config |
| 訓練 | Adam lr 1e-4，不衰減，L2 0，batch 100，1 epoch = 100 次更新，最多 2000 epoch，obs 不正規化 | 檢查點 config |
| 資料 | 同一份 200 條 StackCube demos。每條截到**第一次成功**為止（robomimic 的 demo 也在完成時結束），動作截斷到 [−1, 1]（和 EXP_B2 相同） | 本實驗 |
| 推論 | 從完整的 GMM 抽樣（檢查點的 low_noise_eval = false）。抽到的動作在**同一個分布**下算 log π；entropy 用上界 H(w) + Σ_k w_k H_k，單位是 nats。這是官方 `consistent_query_bc` 修正後的預設 | 程式 |
| 選 checkpoint | 每 50 epoch 存一次（robomimic 的設定）。每個 checkpoint 用 128 回合評估，選成功率**最接近 0.60** 的（同分選較早的），再用 512 回合確認。論文 robomimic state 的 BC 成功率是 0.58–0.60（Table III），Table I 也是挑特定的 epoch 使用 | 本實驗（論文沒寫挑選規則） |
| 過關條件 | 512 回合的成功率在 0.30–0.80 之間。超出範圍就停下來討論 | 本實驗 |

平行環境時，每個 env 各自記錄步數，在自己的第 0、10、20… 步重設 RNN 的 hidden state。

### 4.2 RL 主幹（兩組共用 SAC-REDQ 框架，照程式）

- actor 是 tanh-Gaussian（std 用 exp 參數化）。
- critic 是 10 個 Q 的 ensemble。TD target 從 10 個中隨機取 2 個取 min（`critic_subsample_size` 2）。
- 兩組都沒有 entropy backup，actor loss 也沒有 entropy 項。程式有更新 SAC 的 temperature，但它沒有被用到，所以這裡省略，不影響結果。
- γ 0.99，τ 0.005，batch 256，UTD 4。

**UTD 4 的做法照程式的 `update_high_utd`**：
- 每收一筆環境轉移，就抽 256 筆。
- 切成 4 份 64 筆，各做一次 critic 更新。
- 再用整批 256 筆做一次 actor 更新。

我們有 16 個平行 env，每一個 vector step 收 16 筆，所以接著做 16 次上面的 high-UTD 更新。這樣「每筆轉移的更新量」和論文的單一 env 相同。

replay 容量 2e6，1M 步內不會滿。online 一開始就更新，因為 demos 已經在 replay 裡。

### 4.3 環境與獎勵（照論文／程式的 robomimic 設定，兩組相同）

- **成功就結束回合**：成功那一步的 mask = 0，不再 bootstrap。50 步到時是截斷，mask = 1，會 bootstrap。
  - ManiSkill 設 `ignore_terminations=False`，每個 env 各自 auto-reset。
  - 程式中 robosuite wrapper 在成功時 `truncated = success`，mask = 1 − truncated。
- 獎勵 r̃ = 5·r − 1（Table II：reward scale 5、bias −1）：每步 −1，成功那一步 +4。
- **這和本 repo 過去的 StackCube 實驗不同**：過去是成功後不結束、每步給 1。這次改成論文的設定，因為 Q2RL 的 MC 回報和 −100 的失敗回報都建立在這個設定上。兩組相同，所以不影響公平性。
- demos 放進 online replay（論文的「with data」設定，IBRL 需要）：
  - 每條截到第一次成功，成功那一步 reward 4、mask 0。
  - 約 2.7k 筆（200 條 × 平均 13.7 步）。
  - B 組 demo 列的 a_BC 就是 demo 動作，照程式。

## 5. 控制變因（兩組完全一樣）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 StackCube-v1，state 48 維，pd_ee_delta_pos（4 維），50 步，GPU 模擬，成功即結束（§4.3） |
| 獎勵 | 5·r_sparse − 1 |
| 訓練 env 數 | 16 |
| BC 老師 | 同一個 BC-RNN-GMM checkpoint（§4.1），同樣抽樣。每個 env 每步只查一次 BC。IBRL 需要的 a_BC(s′) 直接用下一步查到的那個（不另外查） |
| demos | 同 200 條，同樣截斷，同樣預載進 online replay |
| RL 框架 | SAC-REDQ：ensemble 10、subsample 2、tanh-Gaussian、無 entropy backup、γ 0.99、τ 0.005、batch 256、UTD 4（§4.2） |
| 環境步數 | 每 run 1,000,000 步。B 組的 100 回合 rollout（≤ 5,000 步）也算在裡面 |
| 評估 | 每 20k 步（論文的 eval_interval），128 回合，固定種子 10000 + 100·seed。主要評估各組實際部署的策略：RL 取 mode，BC 抽樣，用 hard 規則選擇（兩份程式的評估都這樣做）。另報 RL 單獨的成功率。最後在 1M 步用 512 回合評估，種子 50000 + 1000·seed |
| seeds | 0、1、2 |
| 資源 | 只用 GPU 1，taskset -c 0-9，原始資料放 `runs/tmp2/EXP_B3/` |

**官方程式中有、但我們不照做的地方**（為了公平和正確，兩組都改）：
1. 官方 IBRL 的 mask 是 1 − done（只看時間到），成功後仍然 bootstrap。官方 Q2RL 已經改成成功時 mask = 0。這裡兩組都用成功時 mask = 0。
2. 官方 IBRL 每步查兩次 BC（s 和 s′），會讓 RNN 的狀態每步前進兩格。這裡每步只查一次。
3. 官方 Q2RL 的橫軸把 rollout 算成 max_traj_length × 回合數。這裡用實際走過的步數。
4. 官方 IBRL 的 soft 選擇把 softmax 後的機率當成 logits 再丟進 `jax.random.categorical`，等於多做一次 softmax，選 BC 的機率被壓到 0.27–0.73 之間。IBRL 原本的規則是 P(BC) = softmax(β·[Q_RL, Q_BC])_BC，這裡照 IBRL 原本的規則（訓練時的動作選擇和 TD target 都一樣）。這只影響對照組，而且是讓它照它自己論文的設計運作。

## 6. 評估指標與判讀標準（先固定，跑完不改）

指標（每個 seed 各算一次）：
- **SR@100k / 300k / 500k**：論文 Table III 的讀點，128 回合。**SR@1M** 用最後的 512 回合。
- **Init**：online 第 0 步的部署成功率。A 組是還沒更新時，B 組是 Q-Estimation 之後。
- **AUC₀₋₁₀₀ₖ**、**AUC₀₋₁ₘ**：該區間內所有評估成功率的平均。
- **S_BC**：部署成功率的 3 點移動平均第一次 ≥ BC 成功率（§4.1 的 512 回合值）時的步數。沒有到達就記為 1M（censored）。
- **S90**：只報告。
- **BC 動作比例**：訓練中和評估時分別記錄，對應論文 Fig. 5。

判讀（B 對 A）：
- **H1 起步較好**（論文主張）：
  - B 的 Init ≥ 0.5 × BC 成功率；
  - 且 AUC₀₋₁₀₀ₖ(B) − AUC₀₋₁₀₀ₖ(A) 的平均 ≥ +0.10，至少 2/3 seeds 為正。
- **H2 更快達到 BC 水準**（論文主張）：
  - S_BC(B) < S_BC(A) 在至少 2/3 seeds 成立；
  - 且 3 seeds 平均的 S_BC(B) ≤ 0.5 × S_BC(A)。
- **H3 超越 BC**：B 的 SR@500k 平均 ≥ BC + 0.10，且至少 2/3 seeds 高於 BC。
- **H4 最終不比 IBRL 差**：SR@1M(B) − SR@1M(A) 的平均 ≥ −0.05。
  - 也報 500k 的差。論文自己的 Square 在 500k 是 IBRL 0.94 > Q2RL 0.81，所以 H4 不成立也是可能的結果。
- H1 和 H2 都成立，才算在 StackCube 重現「Q2RL 比 IBRL 快」。

**如果論文主張成立，應該看到**：
1. B 在 online 第 0 步就接近 BC 的成功率：gate 大多選 BC，而且 actor 已經用 BC 預訓練。A 在第 0 步很低，因為 critic 是隨機的。
2. B 的 BC 動作比例在前 100k 步內降到 50% 以下，成功率仍然不低於 BC（Fig. 5）。A 的 BC 比例比較平。
3. B 的 S_BC 明顯早於 A。論文 Can 的對照：IBRL 在 100k / 300k / 500k 是 0.02 / 0.32 / 0.54，Q2RL 是 0.76 / 0.86 / 0.85。
4. 後期 A 可能追上，甚至超過 B，就像論文的 Lift 和 Square。B 也可能停在 1.0 以下，論文 §IV-C 提到 BC loss 有時會擋住完美的成功率。
5. 本 repo 過去的 StackCube 結果是 IBRL 學得很快（500k 時約 0.85）。如果 A 這次也很快，差距會集中在前 100k，H1 比 H2 更有機會成立。

**一定會記錄的診斷量**：
- Q-Estimation：critic、V、actor 的 loss 曲線；MC、log π、H 的平均值。
- gate：Q_RL 和 Q̂_BC 的平均，以及兩者的差。
- 訓練和評估時的 BC 動作比例。
- critic 的 Q 平均、actor 的 NLL。
- 訓練中的成功率。
- SPS、總耗時、GPU 記憶體。

## 7. 步驟

| 步驟 | 內容 | 過關條件 | 跑在哪 |
|---|---|---|---|
| B3-0 | 寫程式與 CPU 測試，檔案見下表 | 新舊測試全過 | CPU |
| B3-1 | 訓練 BC-RNN-GMM，選 checkpoint，用 512 回合確認 | 成功率 0.30–0.80（§4.1） | GPU 1 |
| B3-2 | smoke：A、B seed 0 各 60k 步。B 組含 rollout 和 20k 次 Q-Estimation | 見下方 smoke 檢查 | GPU 1 |
| B3-3 | 正式 P1：A、B seed 0 並行，跑完先出 partial 圖 | smoke 全過 | GPU 1 |
| B3-4 | 正式 P2：A、B seeds 1、2，共 4 個 run，2–3 個並行（看 GPU 1 上 EXP_B2 的用量） | P1 完成 | GPU 1 |
| B3-5 | 彙整：`results/EXP_B3/` 的圖表和 summary.md，`results/README.md` 加一節 | 逐 run 確認完成 | CPU |

**B3-0 要寫的檔案**：

| 檔案 | 內容 |
|---|---|
| `experiments/exp_b3_bc.py` | BC-RNN-GMM 的訓練、選 checkpoint、評估 |
| `experiments/exp_b3_agents.py` | SAC-REDQ 核心，加上 Q2RL 和 IBRL 兩種模式 |
| `experiments/exp_b3_run.py` | worker：partial reset、MC 回報、Q-Estimation、online 迴圈 |
| `experiments/exp_b3_check.py`、`experiments/exp_b3_results.py` | 自動檢查、畫圖與出表 |
| `experiments/test_exp_b3.py` | 測試 |
| `scripts/run_exp_b3.sh` | launcher：先複製程式快照、守住 GPU 1、detached 執行 |

**B3-0 的測試項目**：
- MC 回報，包含全失敗時的 −100。
- GMM 的 log π 和 entropy 上界，和 torch 的 distribution 比對。
- 每個 env 各自重設 RNN。
- demo 截斷在第一次成功。
- partial reset 時的 mask。
- Q2RL 的 hard gate、IBRL 的 soft 和 hard 選擇。
- UTD 的切法（4 份 64 筆加 1 次 actor 更新）。
- Q2RL actor loss 的混合比例。
- ensemble 的 subsample。

**B3-2 smoke 的檢查**：
- run 有完成，數值都是有限值，20k、40k、60k 都有評估。
- B 組的 Q-Estimation loss 有下降，Init 有記錄。
- BC 動作比例在 (0, 1) 之間。
- Q̂_BC 的各項都有限。
- 量到 SPS 和 GPU 記憶體，用來決定並行數。

**預計時間**：
- B3-0：寫程式約 3–4 小時。
- B3-1：BC 訓練最多 200k 次更新，加上約 40 個 checkpoint 的評估，約 40–60 分鐘。
- B3-2：約 30 分鐘。
- 正式 run：每個 run 有 1M 次 high-UTD 更新，每次 4 個 critic 更新加 1 個 actor 更新，粗估每個 run 1.5–3 小時。
  - P1 約 1.5–3 小時就能看到第一張對比圖。
  - 6 個 run 全部約 5–9 小時。
  - 如果 GPU 1 同時在跑 EXP_B2，會更久。smoke 量到實際速度後再回報。

## 8. 和論文不同之處（全部列出）

1. 任務換成 ManiSkill StackCube，論文是 robomimic 和 D4RL。BC 照論文的 GMM-RNN 設定，用我們的 200 條 demos 重新訓練（論文用的是 robomimic 的 ph 資料）。
2. 用 16 個平行 env，論文是單一 env。每筆轉移的更新量相同（§4.2）。
3. 3 seeds，論文是 5 seeds。評估每次 128 回合，論文是 20 回合。
4. StackCube 沒有論文的 w、Q-Estimation 步數。這裡用 robomimic Lift、Can 的值：w = 0.3、20k 步，事先定好，之後不調。
5. 選 BC checkpoint 的規則（最接近 0.60）是我們訂的，論文只列出用了哪個 epoch。
6. 1M 步。論文 state 任務是 500k；500k 的數字照樣報告（SR@500k）。
7. §5 列的三個官方程式問題，兩組都改成正確、相同的做法。
8. 沒有實作 SAC temperature（程式有更新，但沒有用到）。

### 8.1 實作時照官方程式確認的細節（第二版補充）

- critic 的 10 個成員各有自己的 MLP，但**最後的 Dense(1) 是 10 個成員共用的**：官方 `Critic` 把 Dense(1) 放在 vmap 之外。這裡照做。
- MLP 每層的順序是 Dense → Dropout（只有 IBRL 的 actor）→ LayerNorm（eps 1e-6）→ 啟動函數，最後一層 hidden 也一樣。權重用 orthogonal(√2) 初始化（輸出層也是），bias 為 0。actor 的 std = exp(log_std)，截在 [1e-5, 10]。
- Q-Estimation 的 actor NLL 用 rollout 實際執行的動作（截到 ±0.99）。online 時 Q2RL 的 actor NLL 用 replay 裡存的 a_BC。demo 列的 a_BC 是 demo 動作。
- IBRL 的 demo 列：a_BC(s′) 用 demo 的下一個動作（最後一列用自己的動作），和官方程式的 demo loader 一樣。
- BC 的動作會先截到 [−1, 1] 才執行，replay 存的也是截過的動作。log π 用截之前的原始樣本計算，和官方的 `consistent_query_bc` 一樣。
- Q2RL 的 100 回合 rollout：16 個 env 各自 auto-reset，依 (第幾回合, env 編號) 的順序取前 100 回合，也就是 env 0–3 各 7 回合、其他 env 各 6 回合。這樣選哪些回合和回合長短無關，不會偏向比較早結束的成功回合。所有 env 實際走過的步數都算進預算。rollout 結束後，online 和 IBRL 組一樣從 `reset(seed)` 開始。
- 評估：64 個 env 同步跑 50 步，不因成功而提前結束，成功率用 success_once。在「成功即結束」的設定下，success_once 和成功率完全一樣。
- CUDA graph 擷取前先做 2 輪暖身更新（每輪 16 次 high-UTD），記在 `warmup_updates`，占總更新數約 0.003%。

## 9. 需要使用者決定的事

- **D1 BC 老師**：EXP_B2 的 flow BC 給不出 Q2RL 需要的 log π 和 H。
  - 建議：EXP_B3 另外訓練論文用的 BC-RNN-GMM，A、B 兩組共用（§4.1）。
  - flow BC 跑完後照樣回報它的成功率，但不在 EXP_B3 使用。
- **D2 網路超參數（M6）**：
  - 建議（論文的做法，App. B）：兩個方法各用自己論文的網路和學習率。
  - 另一個選項（更嚴格的控制）：IBRL 也用 Q2RL 的 [512, 512, 512]、ReLU、lr 3e-4，讓兩組只差 M1–M5。
- **D3 環境設定**：成功即結束、獎勵 5r − 1（§4.3）。建議照論文。
- **D4 規模**：1M 步、16 env、3 seeds。
- **D5 GPU 1 的排程**：EXP_B2 接下來也要在 GPU 1 跑正式實驗。兩邊加起來同時最多 3 個 ManiSkill run，需要決定誰先跑。

**使用者的決定（2026-12-14）**：全部照建議。
- D1：BC-RNN-GMM，兩組共用。
- D2：各用自己論文的網路設定。
- D3：成功即結束、獎勵 5r − 1。
- D4：1M 步、16 env、3 seeds。
- D5：EXP_B3 排在 EXP_B2 後面，要跑 smoke。

## 10. 執行（第二版）

- **程式**：
  - `experiments/exp_b3_bc.py`、`experiments/exp_b3_agents.py`、`experiments/exp_b3_run.py`
  - `experiments/exp_b3_check.py`、`experiments/exp_b3_results.py`、`experiments/test_exp_b3.py`
  - `scripts/run_exp_b3.sh`
  - `experiments/maniskill_core.py` 的 `make_stackcube_env` 加了 `sim_backend` 參數，預設還是 `gpu`，只給 CPU 測試用。
- **CPU 驗證**：
  - `scripts/run_exp_b3.sh test`：22 個測試全過。
  - 端對端：GPU 藏起來，用 ManiSkill CPU 模擬，1 個 env。BC 小量訓練 → 兩組各 240 步，含 Q2RL 的 rollout 和 Q-Estimation、gate、high-UTD、評估、最後評估，全部跑完。check 和 results 腳本也試跑過。
- **佇列**：`scripts/run_exp_b3.sh queue` 啟動 detached 的鏈：
  - 執行程式快照 `runs/tmp2/EXP_B3/source-chain/`，狀態寫到 `runs/tmp2/EXP_B3/status`。
  - 和 EXP_B2 共用 GPU 1 的 3 個位子。B3 的工作要等 EXP_B2 的 18 個 run **全部開始**後，再等有空位，才開始。
  - 順序：
    1. BC 訓練、選 checkpoint、512 回合確認。不在 0.30–0.80 之間就停。
    2. smoke：ibrl s0 和 q2rl s0 各 60k 步，自動檢查沒過就停。
    3. 正式 6 個 run，順序 ibrl s0、q2rl s0、ibrl s1、q2rl s1、ibrl s2、q2rl s2。
- **要跑 smoke 的原因**：
  - 這次是新程式。
  - 第一次在 GPU 上用 16 個 env 各自 reset。
  - 第一次用 BC-RNN-GMM 老師。
  - 而且 B3 每一步的更新量大約是 B2 的 10 倍，要先量 SPS 和 GPU 記憶體。
