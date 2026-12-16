# EXP_B2 TIGER+IBRL 對 IBRL：StackCube 重現比較

2026-12-14 開跑前訂定，同日依使用者回饋第二版：四組加一組消融、3M 步、分批先看 soft。狀態：計畫已定，等使用者說開始寫程式。

論文：Asayesh et al., *Task-Space Imitation Guidance for Efficient Reinforcement Learning*（TIGER），arXiv 2610.07527v2，`docs/Tiger2610.07527v2.pdf`（文字版 `docs/Tiger2610.07527v2.txt`）。下文「§x / Eq. x / Table x」指論文編號。

## 1. 問題與假設

TIGER 不把 BC 當成可執行動作，而是當成「短期末端位置的參考」：
- online 時每 T_H 步查詢一次 BC，把預測的 action chunk 經控制器映射轉成末端（EEF）目標位姿。
- 給 RL 密集進度獎勵 m_{t+1} − m_t，並把目標位姿加進觀測。
- online 之前，用 GA-CQL 在 demo 上預訓練 actor 和 critic。

論文主張（Table 1、2）：TIGER+IBRL 比同 backbone 的 IBRL 更早到達 50% / 90% 成功率，最終成功率持平或更高。

本實驗問：
1. **在我們的 StackCube（state、sparse、200 demos）上，加上 TIGER，IBRL 是否學得更快，且最終成功率不變差？** hard、soft 兩種 IBRL 各比一次。
2. TIGER 的增益有多少來自 offline 預訓練，多少來自 online 引導？

### IBRL 和 TIGER 何時查詢老師

- IBRL 只在 online 用老師。每一步讓 BC 提出一個候選動作，和 RL 的候選比 Q（執行）。每次更新時，TD target 在 s′ 也比較老師和學生的動作（bootstrap）。
- TIGER 也在 online 查詢老師：每 10 步查一次 BC 的 chunk，算出目標位姿 x^g（Algorithm 1）。訓練和部署時都要查。在 TIGER+IBRL 中，IBRL 那一份「每步查老師」也照常進行。
- TIGER 另外多一個 offline 預訓練：只用 demo，用 BC 給 demo 狀態算 x^g。
- 所以「TIGER 去掉預訓練」（E 組）和 IBRL 一樣只在 online 學習，差別只剩 online 的目標觀測和密集獎勵。這就是論文 Fig. 2 的「TIGER w/o pretraining」。

### hard 與 soft（IBRL 原論文的兩種選擇規則，見 `roadmap_ibrl_compare.md` §B1）

- **hard**：Q 高的那個動作一定被選。
- **soft**：以 σ(β · (Q̄_T − Q̄_L)) 的機率選老師，β = 10。
- 兩處用同一規則：執行時選誰的動作，以及 TD target 在 s′ 用誰的動作。
- IBRL 官方：robomimic 用 soft，Meta-World 用 hard。

本 repo 過去的結果：
- FetchPush 3 seeds：soft 明顯快於 hard。
- StackCube 45.9% 老師只有 seed 0：0–1M AUC hard 0.704、soft 0.663。

hard 和 soft 哪個在 StackCube 比較好還沒有定論，所以兩種都做。

## 2. 組別

|組|名稱|IBRL 規則|TIGER 線上引導（M1 + M2）|GA-CQL 預訓練（M3）|
|---|---|---|---|---|
|A|`ibrl_soft`|soft|無|無|
|B|`tiger_soft`|soft|有|有|
|C|`ibrl_hard`|hard|無|無|
|D|`tiger_hard`|hard|有|有|
|E|`tiger_soft_nopre`|soft|有|無|

比較：
- B vs A、D vs C：TIGER 的整體效果（論文的主張）。
- B vs E：預訓練的效果。
- E vs A：只有 online 引導的效果。
- A vs C：hard 和 soft 在這個設定下的差別（探索性）。

## 3. 操作變因（TIGER 組與對應 IBRL 組只差這三項，對應論文 §4 與 Appendix E 第一段）

|#|元件|IBRL 組|TIGER 組|
|---|---|---|---|
|M1|觀測|s（48 維）|s′ = (s, x^g)：加目標位姿 7 維（位置 3 + 四元數 4），共 55 維。actor、critic 都看 s′；BC 只看 s|
|M2|獎勵|r_env ∈ {0,1}|r′ = λ_TIGER · (m_{t+1} − m_t) + λ_env · r_env（Eq. 3–4）。demo 轉移也用同一規則重算|
|M3|online 前預訓練|無（論文的 IBRL 基線也沒有）|GA-CQL：critic 用 Eq. 7–9／C.6，actor 最大化 Q(s′, π(s′))，只用 demo，不用環境步數。E 組沒有這一項|

M1、M2 都依賴 x^g：
- 每 T_H = 10 步在目前狀態查詢一次 flow BC，得到長度 T_a = 20 的 chunk。
- 經 §4 的映射算出未來末端軌跡，取第 T_H 步的位姿當 x^g（Algorithm 1）。
- StackCube 一回合 50 步、所有 env 同步，所以每回合在 t = 0, 10, 20, 30, 40 更新目標。

對齊度 m(x, x^g) = exp(−λ_p‖p − p^g‖₂) · exp(−λ_q‖q ⊖ q^g‖)，λ_p = 5、λ_q = 10（Table 5）。pd_ee_delta_pos 不控制姿態，所以姿態項接近常數 1；公式照原樣計算，不另外刪掉。

## 4. TIGER 的實作細節（照論文 appendix）

### 4.1 Flow-matching BC（Table 7、E.2；五組共用同一個 checkpoint）

|項目|論文|本實驗|
|---|---|---|
|觀測編碼|每個相機 ResNet-18（FrozenBN）→ 256 維；本體感覺 Linear → 256；拼接後小 MLP（LayerNorm、ReLU、dropout）→ 128 維條件|**改動**：state 輸入沒有影像，以 Linear(48 → 256) 取代影像分支，其餘相同（→ 小 MLP → 128 維）|
|動作頭|條件式 1D UNet，base 128，倍率 (1, 2, 2)，每層 1 個 residual block，FiLM（條件 + flow 時間嵌入 64 維），GroupNorm、SiLU、dropout|相同|
|訓練|conditional flow matching：x_t = t·x_start + (1−t)·ε，t ~ U(0,1)，預測 v* = x_start − ε，MSE|相同|
|推論|ε ~ N(0, I)，10 步 Euler|相同|
|T_a / T_H|20 / 10|相同|
|資料|各任務 demos|同 200 條 StackCube demos（9897 筆）。chunk 超過回合尾端時重複最後一個動作補齊（論文未寫，採 Diffusion Policy 慣例）|
|optimizer、步數、正規化、EMA|**論文未寫**|AdamW lr 1e-4、weight decay 1e-6、batch 256、cosine、obs 與 action 用 demo 統計量正規化、權重 EMA 0.999、訓練 100k step；用最後一個 checkpoint，不依成功率挑|

BC 自己的成功率報兩種，都在 512 個固定種子回合上測：
- chunk 模式：每次執行 chunk 的前 10 步，這是論文的 BC 基線。
- 逐步模式：每步重新取樣、只執行第一個動作，這是 IBRL 實際使用的方式。

### 4.2 控制器映射 F_map（§4.1、Appendix B）

- **Stage 1 g_ctrl（B.2）**：
  - pd_ee_delta_pos 的動作 [−1, 1] 乘 s_u = 0.1 m，轉成位移指令（ManiSkill Panda 預設上下限 ±0.1）。夾爪維度保留在輸入裡。
  - frame 修正 R_fix 預設為單位矩陣（StackCube 的機器人底座沒有旋轉）。擬合時檢查 W 的位置區塊是否近似正對角，不是的話先停下來回報。
- **Stage 2 f_φ（B.3–B.4）**：用 demo 的 (u_t, Δx_t) 擬合線性模型。Δx_t = (p_{t+1} − p_t, 姿態增量軸角)，從 obs 的 tcp_pose（index 18:25）取得。
  - 三個 family 全部掃：
    - I 仿射 + 延遲 δ ∈ {0..30}
    - II 加指令速度的仿射
    - III FIR/ARX，(K, L) ∈ {1, 2, 3, 5, 8} × {0, 1, 2}
  - ridge λ_R ∈ {0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10}。
  - 以 20% 回合 hold-out 的 RMSE 選模，再用全部 demos 重擬合。AR 版本只有在 rollout 誤差較小時才選。
  - FIR 在 chunk 開頭用前一個 chunk 最後 K 個動作 priming（B.6）。
- **Stage 3 Π_eef（B.5）**：從目前量到的位姿累加 Δp̂，姿態以 Exp(ω̂) 左乘。
- 預訓練的 look-ahead（C.1、B.6）用單步批次模式：只用 lag-0 區塊預測 x̂_{t+1}。

### 4.3 獎勵比例（Eq. 5，論文沒有 ManiSkill 的值）

- λ_TIGER = 1.0（Real Franka 和 Humanoid 的值）。
- λ_env 依 Eq. 5、k = 1.5 決定：
  1. 用 flow BC 的 chunk 模式跑 512 回合，同時計算 TIGER 獎勵。
  2. 取失敗回合中 Σ_t (m_{t+1} − m_t) 的最大值，記為 R_fail。
  3. λ_env = max(10, ⌈1.5 · R_fail⌉)。
- 算出的值寫進 run.json，之後不再調整。
- StackCube 成功時每一步都給 r_env = 1（不終止），這點五組相同。

### 4.4 GA-CQL 預訓練（§4.3、Appendix C；B、D 組）

- Loss = TD MSE + λ_cql · [τ · log E_{a~μ} exp(w(s′, a) · Q(s′, a)/τ) − Q(s′, a_data)]。
  - w = 1 − α · r̃_TIGER(s′, a)，λ_cql = 1、α = 1（Table 5）。
  - TD target y = r′ + γ · E_{a~π_RL}[Q̄(s′_{t+1}, a)]（Eq. 8，不含 BC bootstrap）。
  - r̃ 只進 CQL 項，不進 TD target。不加 Cal-QL 下限（C.6）。
- **論文未寫、本實驗採 CQL(H) 慣例**：
  - τ = 1。
  - μ：每個狀態取 10 個均勻隨機動作、10 個 π(s′_t) 加雜訊、10 個 π(s′_{t+1}) 加雜訊。
  - 預訓練 90 個 epoch（論文 Fig. 5 的橫軸長度）：demo 9897 筆、batch 256，約 3.5k 次更新。
- 預訓練完的 actor、critic、target 直接接到 online。

## 5. 控制變因（五組完全一樣）

|項目|設定|
|---|---|
|環境|ManiSkill3 StackCube-v1，state 48 維，pd_ee_delta_pos，sparse，50 步，ignore_terminations，256 個訓練 env|
|demos|同 200 條，9897 筆預載進 replay（和之前的 IBRL 實驗相同）|
|BC 老師|同一個 flow BC checkpoint（§4.1）。論文 A.3：「the same flow-matching BC policy used by both TIGER and IBRL」|
|老師在 IBRL 中的用法|每一步在 s 重新取樣一個 chunk，只用第一個動作當候選，老師無外加雜訊。TD target 用的 π_BC(s′) 直接取下一步當時算的那一個樣本（同一個隨機樣本，不另查詢）。demo 列預先算一次|
|RL backbone|論文 Table 4：γ 0.99、探索 σ 0.1、noise clip 0.3、lr 1e-4、batch 256、actor:critic 1:1、actor 2 層 × 1024 + LayerNorm + dropout 0.5、critic 2 層 × 1024 + LayerNorm、Q ensemble 2、n-step 3、update frequency 2|
|IBRL 比較用的 critic|照 IBRL 官方：target critic，兩個 Q 取 min|
|soft 的 β|β = 10（IBRL 官方）。Q 先除以理論最大值 Q_max = λ_env / (1 − γ) 再比較（IBRL 組 λ_env = 1）。理由見下|
|步數與 seeds|每 run 3M 環境步（和 C5、C6 相同），seeds 0、1、2|
|replay|1M FIFO，demos 在最前面|
|評估|每 25k 步 128 回合，固定種子 10000 + 100×seed；最後 512 回合，種子 50000 + 1000×seed；無探索雜訊|
|資源|只用 GPU 1，taskset -c 0-9，原始資料 `runs/tmp2/EXP_B2/`|

**soft 為什麼要把 Q 正規化**：
- IBRL 官方的 β = 10 是在 robomimic 的 Q 尺度上：成功就終止，Q ≤ 1。
- 我們不終止，γ 0.99 時 Q 最大約 100。TIGER 組又乘上 λ_env，Q 最大約 100 λ_env。
- 同一個 β 直接套用，兩組都幾乎等於 hard，而且 TIGER 組更 hard。這會讓 soft 的比較不公平。
- 除以 Q_max 之後，五組的 soft 選擇在「相對於成功獎勵」的尺度上一樣尖銳，也和官方設定的尺度一致。

TIGER 的預訓練約 3.5k 次 offline 更新，不算環境步數（和論文相同），會另外記錄更新次數與耗時。

**Table 4 有兩項需要在寫程式時對照 IBRL 原始碼確認**：
- 「update frequency 2」我的理解是每 2 個環境步做 1 次更新（UTD 0.5）。256 個 env、3M 步，約 150 萬次更新。
- n-step 3 在我們現有的程式中沒有，需要新寫；五組共用同一份實作。

## 6. 評估方式與判讀標準（先固定，跑完不改）

**主要評估是各方法實際部署的策略**：
- IBRL：學生與 BC 由 Q 選擇，用該組自己的 hard / soft 規則。這是 IBRL 官方的評估方式（`roadmap_ibrl_compare.md` §B1）。
- TIGER：學生 π_RL(s, x^g)，x^g 由 flow BC 每 10 步更新。TIGER+IBRL 部署時同樣經過 IBRL 的 Q 選擇。

次要評估是學生單獨的成功率（本 repo 過去的慣例）。TIGER 組的學生單獨評估仍提供 x^g，因為它的輸入需要 x^g。

指標（論文 Table 1 的定義）：
- S50 / S90：到達 50% / 90% 成功率的環境步數。用連續 3 次評估的移動平均判斷，取第一個 ≥ 門檻的點。
- F：最終 512 回合成功率。
- AUC：0–3M 所有評估成功率的平均。另外報 0–1M 的 AUC，看早期學習。

判讀（B vs A、D vs C 各判一次，E 的兩項同法）：
- **H1 加速（論文主張）**：TIGER 的 S50 在至少 2/3 seeds 早於 IBRL，且 3 seeds 平均的 S50 少 20% 以上；同時 0–1M 的 AUC 差平均 ≥ +0.03，且至少 2/3 seeds 為正。
- **H2 最終不變差**：F 的差（TIGER − IBRL）平均 ≥ −0.03。
- **H3 S90**：只報告，不判讀。
- **H4 預訓練（B vs E）**、**H5 只有 online 引導（E vs A）**：用 H1 的同一規則。
- H1、H2 都過，才算在 StackCube 重現論文主張。只過 H2，代表「沒有加速，但也沒有傷害」。

**如果論文主張成立，應該看到**：
1. B、D 在 0 步就有非零成功率（預訓練的效果，論文 §5.2 的觀察），E 沒有。
2. online 剛開始 B、D 可能短暫下降（論文的 offline-to-online dip）。
3. 之後 TIGER 組比對應的 IBRL 組更早上升，S50 提前。
4. 3M 時 F 接近。
5. E 介於 A 和 B 之間：論文 Fig. 2 中「TIGER w/o pretraining」仍贏 IBRL。

**一定會記錄的診斷量**：
- 每回合的 TIGER 獎勵總和、r_env 總和（確認 Eq. 5：失敗回合的 shaping 回報小於 λ_env）
- 每個目標段結束時的 m
- 執行時選老師的比例、TD target 選老師的比例
- Q 平均、Q / Q_max
- 預訓練 loss 和預訓練後（0 步）的成功率
- SPS 與總耗時

## 7. 步驟、批次順序與過關條件

|步驟|內容|過關條件|跑在哪|
|---|---|---|---|
|B2-0|寫程式與 CPU 測試：映射擬合、m 與獎勵、Eq. 5、增廣 obs、n-step、soft 正規化、GA-CQL loss、flow BC 前向與取樣、launcher validate-only|新舊測試全過|CPU|
|B2-1|擬合控制器映射|hold-out RMSE 比 identity（只做 Stage 1）低；位置 W 近似正對角|CPU|
|B2-2|訓練 flow BC，chunk 與逐步模式各測 512 回合|成功率在 5%–85% 才繼續；超出範圍就停下來討論（太強或太弱都會讓比較失去意義）|GPU 1|
|B2-3|用 BC rollout 決定 λ_env（§4.3）|R_fail 有限；寫進設定檔|GPU 1|
|B2-4|smoke：A、B、C、D、E seed 0 各 100k 步|run 完成、數值有限、評估完整、B/D 有預訓練紀錄、老師比例在 (0, 1)、shaping 回報 < λ_env、量到 SPS 與 2 / 3 並行的速度|GPU 1|
|B2-5|正式，依下表分批|smoke 全過才跑；detached，每批寫 status|GPU 1|
|B2-6|彙整：`results/EXP_B2/` 圖表、summary.md，更新 `results/README.md`。每批完成後先出 partial 圖給使用者看|逐 run 驗證完成；沒跑完的放 partial/ 並標明|CPU|

正式批次（使用者指定的順序，前一批跑完、出圖後才接下一批）：

|批|內容|runs|目的|
|---|---|---|---|
|P1|A `ibrl_soft`、B `tiger_soft`，seed 0|2|最快看到 soft 的對比|
|P2|C `ibrl_hard`、D `tiger_hard`，seed 0|2|hard 的對比|
|P3|A–D，seeds 1、2|8|補足 3 seeds|
|P4|E `tiger_soft_nopre`，seeds 0、1、2|3|預訓練消融|

- 每批 run 數不超過同時上限時，全部一起跑。P1、P2 各 2 個 run 並行。
- P3、P4 用 smoke 量到較快的並行數（2 或 3）排隊。
- P3 跑完 seeds 1、2 時，若最後一輪有空位，先開始 P4，順序不變。

估時：
- B2-0：約 3–5 小時寫程式。
- B2-2：flow BC 訓練約 20–40 分鐘。
- B2-4：smoke 約 20–40 分鐘。
- B2-5：UTD 0.5、1024 寬網路、每步查 flow BC，速度要等 smoke 實測。依舊實驗粗估每 1M 步 1–2.5 小時：
  - 單一 3M run 約 3–7 小時。
  - P1 約 3–7 小時就能看到第一張對比圖。
  - 15 個 run 全部約 1–2 天。
  - smoke 量到的速度如果比這個慢很多，先回報再決定。

## 8. 和論文不同之處（全部列出）

1. 論文用影像（96×96 ViT 給 RL、ResNet-18 給 BC）；StackCube 用 state，所以 RL 網路用 MLP（照 Table 4 的寬度和層數），BC 的影像分支換成 Linear(48 → 256)。
2. 論文動作 7 維（含姿態），pd_ee_delta_pos 是 4 維（位置 + 夾爪），所以 m 的姿態項接近常數。
3. 論文 5 seeds，這裡 3 seeds；步數 3M。
4. 論文沒有 ManiSkill 的 λ_TIGER / λ_env，用 Eq. 5 的規則從資料決定（§4.3）。
5. §4.1 的 BC 訓練超參數、§4.4 的 CQL τ / μ / epoch 數，論文都沒寫，採常見預設，已標明。
6. 256 個平行 env 而不是單一 env；update frequency 換算成 UTD 0.5。
7. TD target 中老師在 s′ 的動作取下一步已算好的那個樣本，不在每次更新重新取樣（五組相同）。
8. 論文沒寫 TIGER+IBRL 用 hard 還是 soft，這裡兩種都做。soft 的 Q 除以 Q_max（§5），因為我們的回合在成功後不終止。

## 9. 使用者確認的決定（2026-12-14）

- 五組、3 seeds、3M 步、P1 → P4 的順序：使用者指定。
- RL 超參數用論文 Table 4：使用者指定（「就用論文的那些」）。這次 IBRL 的數字不和 C 系列、EXP_B1 直接比較。
- 老師用新的 flow BC（五組共用）、主要評估用各自的部署策略、soft 的 Q 正規化：照本計畫的建議，使用者沒有反對。
- GPU：使用者要 Claude 自己跑 smoke 和正式實驗（第一則訊息）。只用 GPU 1，開跑前檢查 GPU 1 沒有其他人的工作。

## 10. 實作紀錄（2026-12-14）

**程式**：
- [experiments/tiger.py](../experiments/tiger.py)：四元數、對齊度 m、控制器映射（三個 family、選模、torch 版 chunk 映射與單步 lag-0）、flow BC（state 編碼 + 1D UNet）、TigerGuide、GA-CQL 項、demo 重標記。
- [experiments/exp_b2_mapping.py](../experiments/exp_b2_mapping.py)：B2-1。
- [experiments/exp_b2_flow_bc.py](../experiments/exp_b2_flow_bc.py)：B2-2 / B2-3。
- [experiments/exp_b2_run.py](../experiments/exp_b2_run.py)：RL worker。不改動共用的 `maniskill_core.py`、`maniskill_exp2_run.py`，舊實驗不受影響。
- [experiments/exp_b2_check.py](../experiments/exp_b2_check.py)、[experiments/exp_b2_results.py](../experiments/exp_b2_results.py)、[experiments/test_exp_b2.py](../experiments/test_exp_b2.py)。
- [scripts/run_exp_b2.sh](../scripts/run_exp_b2.sh)：detached 的批次會先把 `experiments/*.py` 和腳本複製到 `runs/tmp2/EXP_B2/source-<名稱>/`，再從快照執行，所以之後改程式不影響正在跑的 run。

**對照 IBRL 官方程式碼（`train_rl.py`、`rl/q_agent.py`）確認的項目**：
- `update_freq 2`：每 2 個環境步做 1 次 critic + actor 更新，即 UTD 0.5。
- 選擇用 target critic、兩個 Q 取 min。hard 是 argmax；soft 是 softmax(β Q) 抽樣，β = 10。
- 評估時仍用 BC 候選，soft 在評估時也抽樣。
- τ = 0.01，有 actor target，且 actor target 在 bootstrap 時維持 train 模式（dropout 開著）。
- actor loss 是 −min(Q1, Q2)(s, π(s) + 截斷雜訊)。
- 行動時 actor 關閉 dropout。
- n-step 3、γ 0.99。

本實驗都照這些做。

**和官方不同、照論文的地方**：官方的探索 std 是從 1.0 線性降到 0.1（50 萬步），論文 Table 4 寫 σ = 0.1，這裡照論文固定 0.1。

**寫程式時發現並處理的事**：
1. demo 的動作超出 [−1, 1]（最大 ±3.8），環境執行時會截斷。BC 訓練、映射擬合、replay 中的 demo 動作都先截斷到 [−1, 1]，和實際執行的一致。
2. 映射選模：原本用 one-step 誤差比較候選，但 delay d 的模型只在 t ≥ d 的列上算誤差（d = 30 時只剩成功後幾乎靜止的段落，誤差最小卻沒有意義）。改為所有候選都在同一批 hold-out 列上，用線上實際的用法（每 10 步開一次 chunk、開環預測 20 步）的 RMSE 比較。AR 版本仍需贏過最佳非 AR 版本才採用。
3. B2-1 的 frame 檢查改用穩態增益 (I − ΣA)⁻¹ ΣW 的位置區塊。FIR 模型的 lag-0 區塊只是增益的一部分，不能單獨拿來判斷 frame。
4. CUDA graph 擷取前的 2 次預熱各做 128 次真實更新（共 256 次），記錄在 run.json 的 `warmup_updates`。

**B2-1 結果（CPU）**：
- 選出 FIR K = 2，沒有 AR 項，ridge 0。
- hold-out 開環 RMSE：每步 5.1 mm；只做 Stage 1 的 identity 是 32.9 mm。
- 位置穩態增益對角 ≈ 0.39，軸間交叉增益 0.015，gate 通過。
- 檔案：`runs/tmp2/EXP_B2/mapping.json`。

**CPU 測試**：`scripts/run_exp_b2.sh test`，27 passed（新 14、舊 13）。

**GPU 除錯跑**：用只訓練 300 步的臨時 BC，tiger_soft（2 epoch 預訓練）跑 30k 步、ibrl_hard 跑 20k 步，都能完整跑完。
- 更新次數符合 UTD 0.5。
- 和 BC 訓練共用 GPU 時約 715 SPS。

**並行數測試（2026-12-14 12:35–12:45，用臨時 BC 的短 run）**：
- 每個 run 約佔 3 GB GPU 記憶體，大多是兩個 PhysX 場景（訓練 256 envs、評估 64 envs）的預配置。
- 4 個以上會 OOM，所以上限 3 個。
- 2 個 run 時 GPU 使用率已達 98%。
- 改成一條 15 個 run 的優先順序佇列，同時跑 3 個；smoke 也是 3 個並行。

**B2-2 / B2-3（13:07）**：
- flow BC 訓練 100k 步，約 50 分鐘，最後 loss 約 0.005。
- 512 回合評估（種子 20000）：
  - 逐步模式（IBRL 使用的方式）成功 61.9%，曾經成功 68.6%。
  - chunk 模式（論文的 BC 基線，開環執行 10 步）成功 28.1%，曾經成功 35.4%。
- 兩種模式都在 5%–85% 之內，gate 通過。
- Eq. 5：失敗回合 TIGER 進度回報最大 R_fail = 2.81，λ_env = max(10, ⌈4.2⌉) = 10。
- BC 執行自己的 chunk 時，每段結束時的對齊度平均 m = 0.67。
- 檔案：`runs/tmp2/EXP_B2/bc/{flow_bc.pt, bc_eval.json}`。

**B2-4 smoke（13:08–13:23，5 組 seed 0 × 100k，3 個並行）**：全部通過。
- 速度：3 個並行時每個約 300 SPS，2 個並行時 320–440 SPS。
- 0 步部署成功率：tiger_soft 0.10，其他 0–0.04。學生單獨 0 步全部為 0，GA-CQL 預訓練沒有讓學生自己就能成功。
- 100k 步部署成功率：
  - ibrl_soft 0.24、tiger_soft 0.48
  - ibrl_hard 0.30、tiger_hard 0.39
  - tiger_soft_nopre 0.34

  只有 seed 0 的短跑，不作判讀。
- 觀察：soft 組執行與 TD target 選老師的比例都約 0.49–0.51。Q 除以 Q_max 之後，候選動作之間的 Q 差距相對於 Q_max 很小，所以 soft 目前接近一半一半。這是預先定好的規則，不調整，跑完再看後期是否改變。

**B2-5 正式**：2026-12-14 13:23 開始，15 個 run、3 個並行，P1 最先。單一 run 估計約 2.8–3 小時，全部約 14–15 小時。

### 10.x 預算改為 1M（使用者決定，2026-12-14 14:46）

- 每個 run 的步數從 3M 改成 **1M**。原本 3M 跑的 A/B/C seed 0 已經超過 1M（約 1.3M），所以在 14:46 停掉，資料只用到 1,000,192 步（各留 `truncated.json` 標記），不重跑。
- **偏離 §6 的地方：** F 原本是 3M 時的 512 回合 final eval，現在所有 run 一律改用「1M 時最後 3 次評估（950k/975k/1M，3×128 回合）的平均」。原因是停掉的 seed 0 run 在 1M 時沒有 512 回合的 final eval。新跑的 1M run 仍然會做 512 回合 final eval，記成 F512，當作補充。
- 原本的 AUC 0–3M 取消；S50/S90/AUC 0–1M 的判定規則不變。
- 剩下的 12 個 run 在 14:47 以 1M 開始排隊（同時 3 個），順序仍是 P2 > P3 > P4。

### 10.y 排隊順序調整（使用者要求，2026-12-14 15:50）

- E 組（TIGER+IBRL soft、不預訓練）的 s0–s2 移到 seed 1 那一輪（A s1、B s1、D s0）之後跑。其餘順序不變：C s1、D s1、A s2、B s2、C s2、D s2，最後是三個拆解實驗。
- 做法：只用 PID 停掉原本的排程程序（`_formal`），正在跑的 3 個 worker 沒被打斷。新的排程程序 `_formal2` 會把還在跑的舊 worker 算成佔用的位置，有空位才開新 run。拆解實驗的排程程序也重新啟動，等所有 formal 的排程程序和 run 都結束才開始。
- 15:53 再調整一次（使用者要求）：三個拆解實驗最先跑，接著是剩下的 seed 1（E s1、C s1、D s1），最後是全部 seed 2（E、A、B、C、D）。改用排程程式 `_formal3`，`_formal2` 和 `_ablation` 已用 PID 停掉；正在跑的 worker 都沒被打斷。
- 20:30（使用者要求）：三個拆解實驗（0.28 老師、寬度 256、UTD 0.125）各補跑 seed 1、2，共 6 個 run，當插隊實驗（`run_exp_b2.sh cutin`，順序 seed-major）。原因：seed 0 的拆解只和 A s0 比，而 A s0 是 A 三個 seed 裡 AUC 最低的（0.737；s1 0.778、s2 0.789）。seed 0 的結果裡只有寬度 256 明顯較好（AUC 0.853，200K 就到 0.90），0.28 老師沒差（0.747），UTD 0.125 學得較慢（到 0.9 要 575K）。B3 的排程（chain2）也改成會讓插隊實驗先跑；正在跑的 run 都沒被打斷。
