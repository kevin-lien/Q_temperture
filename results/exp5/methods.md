# exp5 研究迴圈：提出過的演算法（機制、實作、結果）

> 2026-12-15 17:30。配合 `summary.md`（成果）與 `roadmap/exp5_round1_ideas.md`、`roadmap/exp5_round2_ideas.md`（事前預測與停損）。這份只寫**每個方法是什麼、和 baseline 差在哪、跑出來怎樣、為什麼**。
> 所有數字：StackCube-v1、老師 bc25（0.22）、200 條示範預載、協定 v3、H100／mani_skill b21、pilot 1M 步；「IBRL」指 Phase 0 的 IBRL soft 三 seed。

## 0. 共用符號與 baseline

- 狀態 s、學生動作 a^L = π(s)（TD3，確定性）、老師動作 a^T = π_T(s)（凍結 BC）、critic Q_i（LayerNorm MLP），min Q = 兩個（或子集）critic 取 min。
- replay：256 envs 同步，每 256 步做 32 次更新（UTD 0.125），batch 256，γ 0.9，Polyak τ 0.005，探索 σ 0.15 + 20% 均勻隨機動作。
- 評估只跑學生 π（確定性），每 50k 步 128 episodes。

| baseline | 誰執行 | TD target 的下一步動作 | 示範怎麼用 | bc25 結果（3M、3 seeds） |
|---|---|---|---|---|
| **IBRL soft** | a^T 機率 σ((Q(s,a^T) − Q(s,a^L))/T)，T = 0.2，否則 a^L | 同一條 soft 規則在 {a^T(s′), ã(s′)} 選 | 預載進 replay（之後被線上資料稀釋） | **0.939 ± 0.021**，到 0.5 300k／300k／350k |
| RLPD | SAC 取樣 | SAC（10 critic，隨機 2 子集 min） | 獨立 buffer，每 batch 一半 | 0.653 ± 0.242，到 0.5 2.25M／未達／2.05M |
| JSRL curriculum | 老師執行前 k 步、學生接手，k 隨成功率遞減 | TD3 | 預載 | 0.782 ± 0.028，到 0.5 0.9–1.05M |

IBRL 在這個設定下的曲線（bc25 三 seed 平均）：0.08 @200k、0.30 @250k、0.54 @300k、0.71 @350k、0.77 @450k、0.83 @500k、0.88 @600k、0.91 @700k；900k–1M last-3 0.914／0.901／0.919。**新方法要贏的是這條。**

---

## 1. 第 1 輪

### A. RLPD-T（arm `rlpd_tg`，mode `rlpd_t`）— ❌ NO-GO
- **想法**：拿 RLPD 的 critic（10 個、對半取樣、Q 不塌）配 IBRL 的老師提案。
- **機制**：學習器 = RLPD（SAC、10 LN critic、128 線上 + 128 示範）。每步同時算 a^L（SAC 取樣）與 a^T，執行 a^T 的機率
  p_T(s) = Φ( mean_i[Q_i(s,a^T) − Q_i(s,a^L)] / max(std_i[·], s_min) )，s_min = 0.05，Φ 為標準常態 CDF。
  TD target 的下一步動作用同一條規則在 {ã(s′), a^T(s′)} 選（target critic 計算）。
- **和 IBRL 的差別**：SAC 骨幹（隨機策略、熵）、10 critic、對半取樣，門控溫度由 ensemble 不確定度決定而非固定 T。
- **實作**：`experiments/maniskill_rlpd.py` 的 `RLPDAgent(teacher, s_min, td_teacher)`、`_next_action`；`EnsembleCritic.q_all`；`maniskill_core.ActionSelector` mode `ens`。
- **結果**（pilot1，s0/s1）：350k 0.52／0.38、500k 0.73／0.76、720k 0.73／0.79、800k 0.86／0.85；IBRL 同步數 0.71、0.83、0.91、0.89。
- **為什麼輸**：(1) SAC 學生早期熵高（log-std 0.78 → −1.9），50/50 混合時學生亂動毀掉老師軌跡；TD3 學生一開始就像示範。(2) 門控漂向老師（teacher fraction 卡高），學生沒拿到足夠自己的資料。(3) Q 在零成功時已 4.0，高估。

### B. DemoReset（未實作）— ⏸️ 需使用者核准
- **想法**：RFCL 式反向課表，50% 環境從示範末段狀態 reset，隨成功率往前推。直接消滅「前 25 萬步零成功」。
- **為什麼沒跑**：動到訓練時的起始狀態分布，協定寫「不得修改 env 來改善數字」，灰色地帶。

### C. 整段老師 episode 混合（`--mode ema --segment 50 --bootstrap soft`）— ❌ 淘汰
- **想法**：E1 的老師比例 p 以**整條 episode** 為單位決定誰執行，保住老師軌跡連貫性。
- **為什麼淘汰**：隊友的 exp5 計畫已涵蓋 E1 系列；Phase 0 顯示 IBRL 每步 50/50 混合在有效老師下並不吃虧（300k 就 0.54）。

---

## 2. 第 2 輪

### D. ResBC（arm `resbc`、`resbc_w`）— ❌ 崩潰
- **想法**：不要讓學生從零學，把凍結的 BC 老師當底座，TD3 只學有界殘差。
- **機制**：a(s) = clip(a_T(s) + α·tanh(r_θ(s)), −1, 1)，α = 0.5；r_θ 最後一層零初始化，所以第 0 步 = 老師。探索加在殘差空間（噪音與 20% 隨機都只動 r，執行動作離老師 ≤ α）。actor loss 用 straight-through 的 clip（clamp 在邊界梯度為 0）加 overshoot 懲罰 Σ_d max(|a_T + αr| − 1, 0)²。`resbc_w`：前 100k 步只訓練 critic（`actor_enabled=False`，獨立 CUDA graph），再解凍 actor。評估跑合成策略。
- **實作**：`maniskill_core.ResidualActor`（`residual`、`compose`、`forward_for_loss`）、`TD3Agent(actor=...)`、`actor_enabled`；旗標 `--residual-alpha`、`--actor-warmup-steps`。
- **結果**：pilot2 s0/s1 50k 0.24／0.27（≈ 老師）→ 100k 0.01／0.01；pilot2b（預熱）解凍後 50k 內同樣掉到 0。`exec/residual_abs_mean` 50k 內 0 → 0.5（tanh 飽和）；Q 只有 0.1–0.2。
- **為什麼崩**：稀疏獎勵下 critic 沒有可靠梯度，DPG 的 ∂Q/∂a 是雜訊，但 actor 照樣沿它走，殘差一路推到 ±α 飽和，把老師推出自己的支撐集；老師 22% 的成功撐不住 critic 讓它及時修正。預熱沒用是因為預熱期間 critic 只看到老師資料，對 a_T ± α 外的動作一樣沒有資訊（**推測**，由 residual 飽和與 Q 尺度推斷）。

### E. IBRL-SS（arm `ibrl_ss`）— ❌ 落後
- **想法**：IBRL 的 Q 早期 ≈ 0 是因為示範被百萬級 buffer 稀釋；學 RLPD 把示範放獨立 buffer，每 batch 一半。
- **機制**：IBRL soft 不變，只改取樣：128 線上 + 128 示範（`demo_buffer`，不預載）。
- **實作**：`TD3Agent(demo_buffer=...)`、`_sample_batch`；旗標 `--symmetric-demos`。
- **結果**（pilot3，1 seed）：50k Q 已 3.06（IBRL ≈ 1），但 250k 0.10、300k 0.16、350k 0.21（IBRL 0.30／0.54／0.71）。
- **為什麼輸**：Q 有尺度 ≠ 學得快；一半 batch 永遠是示範，線上資料的有效 UTD 砍半，學生自己的錯誤修得慢（**推測**）。

### F. ResBC + IBRL 門控（arm `resbc_ibrl`、`resbc_ibrl_a2`）— ❌ 落後／崩潰
- **想法**：D 崩的時候讓門控把執行權退回純老師，資料就不會壞。
- **機制**：學生 = D 的殘差策略（α 0.5，預熱 100k），acting 與 TD target 都用 IBRL soft 在 {a_res, a_T} 選。`_a2`：α 0.2（第 2 次調參，超出 ≤1 預算，只當偵察）。
- **結果**：pilot4 s0/s1 150k 0.09／0.00、300k 0.24／0.18（IBRL 0.01／0.54）；pilot6 α 0.2：50/100/150k 0.24／0.09／0.04，殘差一樣飽和到 0.63。
- **為什麼輸**：門控確實讓 Q 比 D 高一個量級（1.6–1.9 vs 0.2）、殘差 150k 後從 0 回升到 0.24，但輸給從零起步的 TD3 學生：殘差的搜尋空間被 α 鎖在老師附近，而老師只有 22%，好的策略不在老師 ± α 內。**結論：殘差／老師底座這條線在稀疏 + DPG 下不可行。**

### G. IBRL-QF（arm `ibrl_qf`）— ❌ NO-GO（持平偏上）
- **想法**：稀疏獎勵下 DPG 梯度弱；replay 裡已經有成功過的動作（示範 + 老師執行 + 學生自己），用 Q 當濾器直接模仿「比目前策略好的」那些。
- **機制**：actor loss = −Q(s,π(s)) + λ·mean[ 1[minQ(s,a) > minQ(s,π(s))]·‖π(s) − a‖² ]，a = minibatch 裡實際執行過的動作，λ = 1。其餘同 IBRL soft。記錄 `train/replay_bc_accept_fraction_total`。
- **和 Q-filter BC（Nair 2018）／LQBC 的差別**：濾的是**全部 replay 動作**而不是只有示範，且和 IBRL 門控疊加。
- **實作**：`TD3Agent._replay_bc`、`replay_bc_lambda`；旗標 `--replay-bc 1.0`。
- **結果**（pilot5 s0，1M 完成）：300k 0.57、450k 0.90、550k 0.92、750–850k 0.85／0.92／0.88，**last-3 0.948**，到 0.5 300k；IBRL 0.54、0.77、0.85、0.87／0.89／0.93，last-3 0.914／0.901／0.919。
- **判讀**：450–550k 領先 +0.05–0.07，之後平台和 IBRL 交錯，1M 高 +0.04 但 < 門檻 0.96，起步沒變快。效果是「平台略穩」不是「學得快」。

### H. IBRL-Ens（arm `ibrl_ens`，mode `ens`）— 🔄 最有希望
- **想法**：IBRL 的 T = 0.2 寫死、兩個 critic 的 Q 差在早期是雜訊；拿 A 的 ensemble 門控（資料驅動溫度）和 RLPD 的 10 critic，但骨幹保持 TD3 學生。
- **機制**：10 個 LN critic；actor 目標 = ensemble 平均 Q；TD target 用隨機 2 子集 min（REDQ）。acting 與 TD target 的門控：p_T = Φ( mean_i[Q_i(a^T) − Q_i(a^L)] / max(std_i[·], 0.05) )，critic 一致時近乎 argmax、不一致時近 0.5。
- **實作**：`maniskill_core.EnsembleQ`（包 `maniskill_rlpd.EnsembleCritic`）、`BOOTSTRAP_RULES` 的 `ens`、`ActionSelector` mode `ens`；旗標 `--critics 10 --bootstrap ens`。
- **結果**：s0（1M 完成）150k 0.12、200k 0.19、**250k 0.57**、350k 0.74、550k 0.94，last-3 0.932，到 0.5 **250k**；s1（跑中）200k 0.20、**250k 0.62**、300k 0.70、350k 0.85、400k 0.86、450k 0.945、500k 0.945（IBRL 0.08／0.30／0.54／0.71／0.74／0.77／0.83，350k 起 **+0.12–0.17**），到 0.5 **250k**；s2 剛啟動。
- **判讀**：到 0.5 提早約 50k，s1 的 350–500k 段明顯超出 IBRL 三 seed 區間。GO 要看 s1 到 0.5 的步數（≤ 240k）與 3 seed 的 1M。

### G+H. IBRL-Ens-QF（arm `ibrl_ens_qf`）— 🔄 s0 持平，s1 跑中
- **機制**：H 加 G 的 λ = 1 模仿項。
- **結果**：s0（1M 完成）300k 0.62、400k 0.83、450k 0.88、650k 0.95，之後 800k–1M 0.89／0.88／0.93／0.95／0.91，last-3 0.930；IBRL 0.54／0.74／0.77／0.88。
- **判讀**：300–650k 領先 +0.07–0.11，平台回到 IBRL 水準；和 G 單獨版一樣「早中段快、平台持平」。

### I. n-step return（arm `ibrl_n3`、`ibrl_qf_n3`、`ibrl_ens_n3`、`ibrl_ens_qf_n3`）— ❌ `ibrl_ens_n3` 停損
- **想法**：γ 0.9、H 50、只有最後一步給 reward，1-step TD 把成功訊號往前傳要 ~50 次更新鏈；3-step 回報縮短鏈。
- **機制**：run loop 以同步 episode 為界累積 3 步：存 (s_t, a_t, Σ_{k<3} γ^k r_{t+k}, s_{t+3}, steps=3)，episode 尾端的不足 3 步各自以實際長度存入；TD target 以 γ^steps bootstrap。老師門控、IBRL 規則不變。
- **實作**：`GPUReplayBuffer.steps`、`_td_target(steps=)`、`maniskill_exp2_run.py` 的 `nwin`；旗標 `--nstep 3`。
- **結果**（pilot10 `ibrl_ens_n3` s0）：150k／200k／250k／300k = 0／0／0／0.07（`ibrl_ens` s0 同步數 0.12／0.19／0.57／0.64）→ 300k 規則停止。
- **診斷數字**：Q 均值 50k 1.05 → 150k 0.64 → 300k 1.30，critic loss 0.17–0.20（`ibrl_ens` 約 0.1 以下），老師執行比例 0.42 → 0.62（門控漂向老師）：critic 學不穩，學生沒被選上。
- **為什麼輸**（**推測**）：n-step 的中間動作是「老師／學生混合 + 探索噪音」執行的，off-policy 偏差在 50/50 混合下特別大；加上 ignore_terminations 讓 episode 邊界的 bootstrap 與 3 步回報對不上。純 `ibrl_n3` 未跑，n-step 這條線先關，等看過 pilot10 的 Q 曲線再決定。

---

## 3. 目前的排名與下一步

| 方法 | 到 0.5（IBRL 300k） | 1M last-3（IBRL 0.911） | 狀態 |
|---|---|---|---|
| H `ibrl_ens`（3 seeds） | 250／250／300k；到 0.9 550／450／550k（IBRL 850／600／700k） | 0.919 ± 0.009 | 速度 +21%，平台持平 |
| G+H `ibrl_ens_qf`（3 seeds） | 300／300／300k；到 0.9 550／500／600k | **0.952 ± 0.018**（0.930／0.974／0.953） | 平台 +0.04，三 seed 皆高於 IBRL |
| G `ibrl_qf`（1 seed） | 300k | 0.948 | 單 seed |
| A、D、E、F、I | — | — | 停損 |

累積教訓：(1) 在有效老師下，IBRL 的「TD3 學生 + 老師提案 + TD target 裡的老師動作」是硬核心，換骨幹、換取樣、換底座都更差；(2) 沿 IBRL 加料能改的是**早中段速度**（H、G+H）和**平台穩定度**（G），不是 1M 的高度，因為 IBRL 自己 1M 已 0.90–0.92、天花板近；(3) 比較要靠 3 seed，單 seed +0.03 在噪音內。
下一個若要再提新方法，方向應是「讓 H 的早期優勢更大」（例如門控的 s_min、老師提案也加探索噪音），而不是再改學習器結構。
