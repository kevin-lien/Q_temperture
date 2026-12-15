# exp5 研究迴圈：提出過的演算法（機制、實作、結果）

> 2026-12-15 18:40（補完整數學式）。配合 `summary.md`（成果）與 `roadmap/exp5_round1_ideas.md`、`roadmap/exp5_round2_ideas.md`（事前預測與停損）。這份只寫**每個方法是什麼、和 baseline 差在哪、跑出來怎樣、為什麼**。
> 所有數字：StackCube-v1、老師 bc25（0.22）、200 條示範預載、協定 v3、H100／mani_skill b21、pilot 1M 步；「IBRL」指 Phase 0 的 IBRL soft 三 seed。

## 0. 共用符號、TD3 學習器與 baseline

### 0.1 符號
- 狀態 s ∈ ℝ⁴⁸、動作 a ∈ [−1, 1]⁴（`pd_ee_delta_pos`）。sparse reward r ∈ {0, 1}，horizon H = 50，γ = 0.9。
- 學生 π_θ（確定性）、老師 π_T（凍結 BC，bc25 / bc50）；a^L = π_θ(s)、a^T = π_T(s)。
- critic Q_{φ_i}，i = 1..N（LayerNorm MLP 256×256）；target 網路 π_θ′、Q_{φ′_i}。IBRL／TD3 為 N = 2，Ens 為 N = 10。
  - 兩個 critic 時 **Q̲(s,a) := min(Q_{φ₁}, Q_{φ₂})**；N = 10 時 Q̲ := min_{i∈K} Q_{φ_i}，K 為每次重抽的 2 元子集（REDQ）。
- transition (s, a, r, s′, m)，m = 1 − done（`ignore_terminations=True` 下只有 time-limit 截斷不算 done，所以 m 幾乎恆為 1）。
- mini-batch B，|B| = 256；每 256 個環境步做 32 次 critic 更新（UTD 0.125）。

### 0.2 TD3 學生（所有非 RLPD 的組共用）
執行動作（探索）：
  a_exec = { U[−1,1]⁴　　　　　　　　　　以機率 0.2
　　　　　　clip(π_θ(s) + ε, −1, 1), ε ~ N(0, 0.15² I)　否則 }
（有老師的組再經過 §0.3 的門控決定執不執行 a^T。）

Critic 更新：
  ã′ = clip(π_θ′(s′) + clip(ε′, −0.5, 0.5), −1, 1), ε′ ~ N(0, 0.2² I)
  a′ = 下一步動作（純 TD3：a′ = ã′；有老師的組見 §0.3）
  y  = r + m · γ · Q̲′(s′, a′)
  L_Q(φ) = (1/|B|) Σ_{(s,a,r,s′,m)∈B} Σ_{i=1}^{N} ( Q_{φ_i}(s,a) − y )²

Actor 更新（每 2 次 critic 更新做 1 次，policy delay 2）：
  L_π(θ) = −(1/|B|) Σ_{s∈B} Q_{φ₁}(s, π_θ(s))　　　（N = 10 時改用 (1/N)Σ_i Q_{φ_i}）
Polyak：φ′ ← (1−τ)φ′ + τφ，θ′ 同，τ = 0.005；Adam lr 3e-4。
示範：200 條 RL demo 在第 0 步一次性 `add_batch` 進 replay，之後與線上資料一起均勻取樣（無任何保護）。
評估只跑 π_θ（確定性），每 50k 步 128 episodes。

### 0.3 Baseline
**IBRL soft**（Phase 0 對照組，隊友配方）。Q-gap 與門控：
  Δ(s) = Q̲(s, a^T) − Q̲(s, a^L)
  P(執行 a^T | s) = σ( Δ(s) / T ),　T = 0.2,　σ(x) = 1/(1+e^{−x})
TD target 用同一條規則在 {a^T(s′), ã′} 之間選：
  Δ′ = Q̲′(s′, a^T(s′)) − Q̲′(s′, ã′)
  a′ = a^T(s′) 以機率 σ(Δ′/T)，否則 ã′　⇒　y = r + m γ Q̲′(s′, a′)
每次 acting 與每列 TD target 都要 query 一次老師。

**RLPD**（SAC + N = 10 LN critic + 對半取樣）。
  batch = 128 線上 + 128 示範（獨立 OfflineBuffer，不預載）
  a′ ~ π_ψ(·|s′),　y = r + m γ min_{i∈K} Q_{φ′_i}(s′, a′)　（K 隨機 2 子集；target **不含**熵項）
  L_Q = 平均_{i=1..10} (Q_{φ_i}(s,a) − y)²
  L_π = E_{s∈B, a~π_ψ}[ α log π_ψ(a|s) − (1/10)Σ_i Q_{φ_i}(s,a) ]
  L_α = α · ( H[π_ψ(·|s)] − H̄ ),　H̄ = −d/2 = −2
沒有老師；執行動作直接取樣 a ~ π_ψ。

**JSRL curriculum**：每條 episode 前 k 步執行 a^T、之後 a^L；k 從 H 起依成功率門檻遞減。學習器 = §0.2 純 TD3（a′ = ã′）。

| baseline | 誰執行 | TD target 的 a′ | 示範怎麼用 | bc25 結果（3M、3 seeds） |
|---|---|---|---|---|
| **IBRL soft** | a^T w.p. σ(Δ/0.2) | 同一規則在 {a^T(s′), ã′} 選 | 預載進 replay | **0.939 ± 0.021**，到 0.5 300k／300k／350k |
| RLPD | a ~ π_ψ（SAC） | a′ ~ π_ψ，10 critic 隨機 2 子集 min | 獨立 buffer，每 batch 一半 | 0.653 ± 0.242，到 0.5 2.25M／未達／2.05M |
| JSRL | 前 k 步 a^T，之後 a^L | ã′ | 預載 | 0.782 ± 0.028，到 0.5 0.9–1.05M |

IBRL 在這個設定下的曲線（bc25 三 seed 平均）：0.08 @200k、0.30 @250k、0.54 @300k、0.71 @350k、0.77 @450k、0.83 @500k、0.88 @600k、0.91 @700k；900k–1M last-3 0.914／0.901／0.919。**新方法要贏的是這條。**

---

## 1. 第 1 輪

### A. RLPD-T（arm `rlpd_tg`，mode `rlpd_t`）— ❌ NO-GO
- **想法**：拿 RLPD 的 critic（10 個、對半取樣、Q 不塌）配 IBRL 的老師提案。
- **機制**：學習器 = §0.3 的 RLPD（SAC、N = 10 LN critic、128 線上 + 128 示範），加老師提案。每步取樣 a^L ~ π_ψ(·|s)，對每個 critic 算 gap
  g_i(s) = Q_{φ_i}(s, a^T) − Q_{φ_i}(s, a^L),　μ(s) = (1/N) Σ_i g_i,　σ̂(s) = √( (1/N) Σ_i (g_i − μ)² )
  P(執行 a^T | s) = p_T(s) = Φ( μ(s) / max(σ̂(s), s_min) ),　s_min = 0.05,　Φ(z) = ½[1 + erf(z/√2)]
  即 Welch-t 式「老師比學生好」的信心；critic 一致（σ̂ 小）時 p_T → 1[μ>0]，不一致時 p_T → ½。因 Φ(z) ≈ σ(1.70 z)，等價於 IBRL soft 的溫度換成資料驅動的 T_eff(s) ≈ σ̂(s)/1.7。
  TD target：a′ ~ π_ψ(·|s′) 取樣後，用 target critic 以同一條規則在 {a′, a^T(s′)} 選一個，y = r + m γ min_{i∈K} Q_{φ′_i}(s′, a′_chosen)。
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
- **機制**：策略 = 凍結老師 + 有界殘差
  r_θ(s) = tanh(MLP_θ(s)) ∈ [−1,1]⁴,　u(s) = a^T(s) + α r_θ(s),　π(s) = clip(u(s), −1, 1),　α = 0.5
  MLP_θ 最後一層權重與偏置零初始化 ⇒ r_θ ≡ 0、π ≡ π_T（第 0 步就是老師，不經零成功期）。只有 θ 進 optimizer，π_T 不更新。
  探索在殘差空間：r̃ = clip(r_θ(s) + ε, −1, 1), ε ~ N(0, 0.15² I)；以機率 0.2 改 r̃ ~ U[−1,1]⁴；執行 a_exec = clip(a^T + α r̃)，恆有 ‖a_exec − a^T‖_∞ ≤ α。
  Actor loss（clip 在邊界梯度為 0，老師 gripper 動作常飽和在 ±1，改用 straight-through + 越界懲罰）：
    â = stopgrad(clip(u)) + (u − stopgrad(u))　　（前向 = clip(u)，反向梯度走 u）
    L_π(θ) = −(1/|B|) Σ_s Q_{φ₁}(s, â(s)) + (1/|B|) Σ_s Σ_{d=1}^{4} max(|u_d(s)| − 1, 0)²
  Critic 與 TD target 同 §0.2（a′ = ã′ = clip(π_θ′(s′) + 噪音)，π_θ′ 為合成策略的 target 版）。
  `resbc_w`：前 100k 步 actor 凍結（只跑 L_Q 與 Polyak），之後解凍。評估跑合成策略 π。
- **實作**：`maniskill_core.ResidualActor`（`residual`、`compose`、`forward_for_loss`）、`TD3Agent(actor=...)`、`actor_enabled`；旗標 `--residual-alpha`、`--actor-warmup-steps`。
- **結果**：pilot2 s0/s1 50k 0.24／0.27（≈ 老師）→ 100k 0.01／0.01；pilot2b（預熱）解凍後 50k 內同樣掉到 0。`exec/residual_abs_mean` 50k 內 0 → 0.5（tanh 飽和）；Q 只有 0.1–0.2。
- **為什麼崩**：稀疏獎勵下 critic 沒有可靠梯度，DPG 的 ∂Q/∂a 是雜訊，但 actor 照樣沿它走，殘差一路推到 ±α 飽和，把老師推出自己的支撐集；老師 22% 的成功撐不住 critic 讓它及時修正。預熱沒用是因為預熱期間 critic 只看到老師資料，對 a_T ± α 外的動作一樣沒有資訊（**推測**，由 residual 飽和與 Q 尺度推斷）。

### E. IBRL-SS（arm `ibrl_ss`）— ❌ 落後
- **想法**：IBRL 的 Q 早期 ≈ 0 是因為示範被百萬級 buffer 稀釋；學 RLPD 把示範放獨立 buffer，每 batch 一半。
- **機制**：IBRL soft（§0.3，門控、TD target 全同）不變，只改 mini-batch 的來源：
  B = B_on ∪ B_demo,　|B_on| = |B_demo| = 128,　B_on ~ U(replay),　B_demo ~ U(示範 buffer)
  示範不預載進 replay。L_Q、L_π 在 B 上照常算，等價於對示範 transition 加了固定權重 ≈ (|replay|/200)/2 倍的重要性。
- **實作**：`TD3Agent(demo_buffer=...)`、`_sample_batch`；旗標 `--symmetric-demos`。
- **結果**（pilot3，1 seed）：50k Q 已 3.06（IBRL ≈ 1），但 250k 0.10、300k 0.16、350k 0.21（IBRL 0.30／0.54／0.71）。
- **為什麼輸**：Q 有尺度 ≠ 學得快；一半 batch 永遠是示範，線上資料的有效 UTD 砍半，學生自己的錯誤修得慢（**推測**）。

### F. ResBC + IBRL 門控（arm `resbc_ibrl`、`resbc_ibrl_a2`）— ❌ 落後／崩潰
- **想法**：D 崩的時候讓門控把執行權退回純老師，資料就不會壞。
- **機制**：學生 = D 的殘差策略 a_res(s) = clip(a^T + α r_θ(s))（α 0.5，actor 預熱 100k），再套 IBRL soft 門控：
  Δ(s) = Q̲(s, a^T) − Q̲(s, a_res),　P(執行 a^T) = σ(Δ/0.2)
  TD target 同樣在 {a^T(s′), ã′_res} 之間以 σ(Δ′/0.2) 選，ã′_res = clip(π_θ′(s′) + 噪音)。
  門控選老師時執行的就是純 a^T（殘差為 0），所以殘差崩掉時資料分布會退回老師。`_a2`：α 0.2（第 2 次調參，超出 ≤1 預算，只當偵察）。
- **結果**：pilot4 s0/s1 150k 0.09／0.00、300k 0.24／0.18（IBRL 0.01／0.54）；pilot6 α 0.2：50/100/150k 0.24／0.09／0.04，殘差一樣飽和到 0.63。
- **為什麼輸**：門控確實讓 Q 比 D 高一個量級（1.6–1.9 vs 0.2）、殘差 150k 後從 0 回升到 0.24，但輸給從零起步的 TD3 學生：殘差的搜尋空間被 α 鎖在老師附近，而老師只有 22%，好的策略不在老師 ± α 內。**結論：殘差／老師底座這條線在稀疏 + DPG 下不可行。**

### G. IBRL-QF（arm `ibrl_qf`）— ❌ NO-GO（持平偏上）
- **想法**：稀疏獎勵下 DPG 梯度弱；replay 裡已經有成功過的動作（示範 + 老師執行 + 學生自己），用 Q 當濾器直接模仿「比目前策略好的」那些。
- **機制**：IBRL soft（§0.3）+ 在 actor loss 加 Q-filtered self-imitation 項。對 mini-batch 裡每筆 (s, a)（a = 當時實際執行過的動作，可能來自示範、老師或學生 + 噪音）：
  w(s,a) = 1[ Q̲(s, a) > Q̲(s, π_θ(s)) ]　　（stop-gradient，用線上 critic）
  L_π(θ) = −(1/|B|) Σ_s Q_{φ₁}(s, π_θ(s)) + λ · (1/|B|) Σ_{(s,a)} w(s,a) · ‖π_θ(s) − a‖₂²,　λ = 1
  critic、門控、TD target 全同 IBRL soft。接受率 w̄ 記錄為 `train/replay_bc_accept_fraction_total`。
- **和 Q-filter BC（Nair 2018）／LQBC 的差別**：濾的是**全部 replay 動作**而不是只有示範，且和 IBRL 門控疊加。
- **實作**：`TD3Agent._replay_bc`、`replay_bc_lambda`；旗標 `--replay-bc 1.0`。
- **結果**（pilot5 s0，1M 完成）：300k 0.57、450k 0.90、550k 0.92、750–850k 0.85／0.92／0.88，**last-3 0.948**，到 0.5 300k；IBRL 0.54、0.77、0.85、0.87／0.89／0.93，last-3 0.914／0.901／0.919。
- **判讀**：450–550k 領先 +0.05–0.07，之後平台和 IBRL 交錯，1M 高 +0.04 但 < 門檻 0.96，起步沒變快。效果是「平台略穩」不是「學得快」。

### H. IBRL-Ens（arm `ibrl_ens`，mode `ens`）— 🔄 最有希望
- **想法**：IBRL 的 T = 0.2 寫死、兩個 critic 的 Q 差在早期是雜訊；拿 A 的 ensemble 門控（資料驅動溫度）和 RLPD 的 10 critic，但骨幹保持 TD3 學生。
- **機制**：§0.2 的 TD3 學生，critic 換成 N = 10 個 LN critic，門控換成 A 的 ensemble 規則。
  Critic：L_Q(φ) = (1/(N|B|)) Σ_B Σ_{i=1}^{10} (Q_{φ_i}(s,a) − y)²，所有成員共用同一個 y。
  Actor：L_π(θ) = −(1/|B|) Σ_s (1/N) Σ_i Q_{φ_i}(s, π_θ(s))　（ensemble 平均，非 min）。
  Acting 門控（線上 critic）：
    g_i(s) = Q_{φ_i}(s, a^T) − Q_{φ_i}(s, a^L),　μ = mean_i g_i,　σ̂ = std_i g_i（母體標準差）
    P(執行 a^T | s) = Φ( μ / max(σ̂, s_min) ),　s_min = 0.05
  TD target（target critic）：
    g′_i = Q_{φ′_i}(s′, a^T(s′)) − Q_{φ′_i}(s′, ã′),　p′ = Φ( mean_i g′_i / max(std_i g′_i, s_min) )
    a′ = a^T(s′) w.p. p′，否則 ã′；　K ~ 隨機 2 元子集；　y = r + m γ min_{i∈K} Q_{φ′_i}(s′, a′)
  和 IBRL soft 的差：(i) 溫度由 T = 0.2 變成 T_eff(s) ≈ σ̂(s)/1.7（critic 一致時近乎 argmax、不一致時近 ½）；(ii) target 用 REDQ 子集 min 而非固定兩個 critic 的 min；(iii) actor 梯度來自 10 個 critic 的平均，變異較小。
- **實作**：`maniskill_core.EnsembleQ`（包 `maniskill_rlpd.EnsembleCritic`）、`BOOTSTRAP_RULES` 的 `ens`、`ActionSelector` mode `ens`；旗標 `--critics 10 --bootstrap ens`。
- **結果**：s0（1M 完成）150k 0.12、200k 0.19、**250k 0.57**、350k 0.74、550k 0.94，last-3 0.932，到 0.5 **250k**；s1（跑中）200k 0.20、**250k 0.62**、300k 0.70、350k 0.85、400k 0.86、450k 0.945、500k 0.945（IBRL 0.08／0.30／0.54／0.71／0.74／0.77／0.83，350k 起 **+0.12–0.17**），到 0.5 **250k**；s2 剛啟動。
- **判讀**：到 0.5 提早約 50k，s1 的 350–500k 段明顯超出 IBRL 三 seed 區間。GO 要看 s1 到 0.5 的步數（≤ 240k）與 3 seed 的 1M。

### G+H. IBRL-Ens-QF（arm `ibrl_ens_qf`）— 🔄 s0 持平，s1 跑中
- **機制**：H 的全部（10 critic、ensemble 門控、REDQ target）+ G 的模仿項，λ = 1：
  L_π(θ) = −(1/|B|) Σ_s (1/N) Σ_i Q_{φ_i}(s, π_θ(s)) + (1/|B|) Σ_{(s,a)} 1[Q̲(s,a) > Q̲(s,π_θ(s))] · ‖π_θ(s) − a‖₂²
  其中濾器的 Q̲ 用 §0.1 的隨機 2 子集 min。
- **結果**：s0（1M 完成）300k 0.62、400k 0.83、450k 0.88、650k 0.95，之後 800k–1M 0.89／0.88／0.93／0.95／0.91，last-3 0.930；IBRL 0.54／0.74／0.77／0.88。
- **判讀**：300–650k 領先 +0.07–0.11，平台回到 IBRL 水準；和 G 單獨版一樣「早中段快、平台持平」。

### I. n-step return（arm `ibrl_n3`、`ibrl_qf_n3`、`ibrl_ens_n3`、`ibrl_ens_qf_n3`）— ❌ `ibrl_ens_n3` 停損
- **想法**：γ 0.9、H 50、只有最後一步給 reward，1-step TD 把成功訊號往前傳要 ~50 次更新鏈；3-step 回報縮短鏈。
- **機制**：run loop 以同步 episode 為界維持長度 n = 3 的視窗，每列存 (s_t, a_t, R_t^{(n)}, s_{t+n}, m, n_t)：
  R_t^{(n)} = Σ_{k=0}^{n_t − 1} γ^k r_{t+k},　n_t = min(3, 到 episode 結束的剩餘步數)
  episode 尾端不足 3 步的列各以實際 n_t ∈ {1, 2} 存入（不丟）。TD target 把 γ 換成 γ^{n_t}：
  y = R_t^{(n)} + m γ^{n_t} Q̲′(s_{t+n_t}, a′),　a′ 仍由各 arm 的門控規則在 {a^T(s_{t+n}), ã′} 中選
  注意中間 n−1 步的動作是當時「老師／學生混合 + 探索噪音」實際執行的，沒做 off-policy 修正（無 importance weight、無 Retrace）。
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
