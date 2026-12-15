# exp5：BC 老師（25%／50%）下的 Q-filter 何時有用？E1 vs LQBC vs IBRL vs JSRL

> 狀態：📝 計畫（2026-12-13 起草；20:35 依 dev @ 06dab51 更新：JSRL、FetchSlide 已完成，§4.3 改成統一老師規格）。**尚未開跑**。§7 的決策要全組確認後才進入 S1。
> 來源：`Experiment_Setup.md`（Draft for Confirmation, 2026-12-13）、手寫規劃（demo → BC teacher → RL；demo 塞進 buffer；統一 exploration；重跑 FetchSlide／StackCube／FetchPush；25%／50%；試 LiftPegUpright；baselines E1、LQBC、IBRL、JSRL）、`roadmap_ibrl_compare*.md`（exp4）的結果。
> 規則：`AGENTS.md`、`CLAUDE.md`。GPU 只用 GPU 1，GPU 工作由使用者自己啟動。
> 成果之後放 `results/exp5/<task>/`，原始 run 放 `runs/exp5-<task>/`（ManiSkill 放 `runs/tmp2/`）。

---

## 0. 和草稿不同、對照 repo 後修正的地方

| # | 草稿寫的 | repo 實際狀況（dev @ 39e2b1c） | 本計畫的處理 |
|---|---|---|---|
| 1 | StackCube 45.9% BC 老師 `bc_demos200.pt` 現成 | 不在 `teachers/`，只在伺服器的 `${MANISKILL_OUTPUT_ROOT}/teachers/`，沒有同名 `.json` | 複製進 `teachers/stackcube_bc50.pt`＋`.json`（AGENTS §2） |
| 2 | BC 每 10k 步存快照，再挑 25%／50% | `maniskill_bc.py` **只留最好的一個**，而且 `make_stackcube_env` 沒傳 `env_id`（寫死 StackCube）；`maniskill_demos.py`、`run_maniskill_compare.sh demos/bc` 也寫死 StackCube | 加 `--env-id`、`--save-every`、前 20k 步每 1k 存一次（BC 很快就超過 25%）；另寫挑快照腳本 |
| 3 | Demo 用法「preload only，所有方法一樣」 | **兩個 codebase 不一樣**：ManiSkill 是 `--demo-data` 預先放進 replay（IBRL 式）；Fetch（`repro/`）是 SPReD 式的**獨立 demo buffer，每次更新固定抽 128 筆**（1024 online＋128 demo），而且 demo 會初始化 normalizer | 見決策 D1：同一個任務內所有方法一致即可；跨 codebase 的差異寫進限制 |
| 4 | FetchSlide 和 FetchPush 設定相同 | 起草時 `repro/config.py` 沒有 FetchSlide | ✅ 隊友已加（06dab51） |
| 5 | Fetch BC 老師用 IBRL recipe（3×1024、dropout 0.5） | Fetch 老師的 loader 寫死 2 個 256 隱藏層（`LAYERS = l1..l3`）＋ obs／goal normalizer | 四個任務統一用 3×1024（§4.3）；把 Fetch loader 改成讀任意層數（P6b，向下相容） |
| 6 | JSRL：用「學生的 eval 成功率」推進課程；只有學生的 transition 更新 actor | JSRL 原論文評估的是**組合策略**（老師前 h 步＋學生），而且整條軌跡（含老師那段）都進資料集訓練 | 改成原論文的做法（§3.4） |
| 7 | 方法只有 E1、LQBC、IBRL、JSRL、A0 | 要回答「Q-filter 何時有用」，需要**同一個方法、只拿掉 Q-filter** 的對照組，否則分不出效果是 Q-filter 還是 BC／老師執行本身 | 加 LQBC-noQ（BC 全收）當 Q-filter 對照（§4） |
| 8 | `A0`、`E1 noise-free` 已存在 | `maniskill_compare.py` 的 ARMS 裡**沒有** A0（只有 `learner` mode）、也沒有「E1＋noise-free probe、無 bootstrap」；E1-QB＝現有的 `d_e1_hboot_nf` | 新增 arm `a0`、`e1_nf`、`lqbc_noq`、`jsrl`；`e1qb` 用 `d_e1_hboot_nf` 的設定 |
| 9 | LiftPegUpright 沿用 `pd_ee_delta_pos` | **推測**：只能平移、不能轉手腕的控制模式可能做不到「把棍子翻立」；官方 demo 的 control mode 也要確認 | S2 先檢查 demo 和 control mode；必要時整個任務改用 demo 的 control mode（所有方法一樣） |
| 10 | 機器：3080 Ti server 或 4070 Ti | `CLAUDE.md`／腳本寫死的 GPU 1 UUID 是 **lab-1011（4070 Ti）** 的；在 3080 Ti server 上 `run_maniskill_compare.sh` 會直接拒絕 | 決策 D13：先定一台；用 3080 Ti 就要把 UUID 改成可設定 |

已確認和草稿一致的：老師執行時動作**不加雜訊**（`teacher.actor(obs).clamp(...)`）；`eval/success_rate` 是 **episode 最後一步**的成功率（另有 `eval/success_once`）；ManiSkill 預設探索 σ = 0.15、20% 隨機動作；Fetch 評估每 5k 步、25 個 episode。

---

## 1. 問題與假設

**主問題：Q-filter 什麼時候有用？** Q-filter＝用 critic 的 Q 值決定要不要相信老師的動作。LQBC 用在 BC 標籤上，IBRL 用在「誰執行」和 TD target 上。

**副問題：** E1（老師比例由學生自己的成功率決定）能不能贏 LQBC、IBRL、JSRL？代價（老師查詢次數）多少？

事先寫好的假設（跑完不改；未驗證的原因都是推測）：

| 代號 | 假設 | 依據 |
|---|---|---|
| H1 | Q-filter 的準確率在訓練前期低（sparse、buffer 裡成功資料少），後期變高；demo 預先放進 buffer 會讓前期準確率提高 | exp4 C5：LQBC 前期接受率 25–29%，接近亂選 |
| H2 | 老師越弱（25% vs 50%），Q-filter 相對「全收」的好處越大（LQBC − LQBC-noQ 的差距變大） | 爛標籤越多，過濾越有價值 |
| H3 | 老師越弱，E1 相對 IBRL 越有利 | exp4 C2（FetchPush 18%）E1 贏 IBRL；Part B（54%）打平 |
| H4 | demo 進 buffer 時，StackCube 上 E1（無 bootstrap）輸 IBRL；E1-QB 能追上 | exp4 Part A／§13：IBRL 0.95–0.97 vs E1 0.84；E1-QB 500k 追上 |
| H5（探索性，不預測方向） | JSRL vs E1：整段老師前綴 vs 每步隨機穿插，哪個好 | 兩者都是「老師執行、學生變好就退場」 |

---

## 2. 符號

| 符號 | 意義／公式 |
|---|---|
| s, s' | 狀態、下一個狀態 |
| a^L | 學生提出的動作（含探索雜訊）：a^L = clip(π(s) + ε)，ε ~ N(0, σ²)；ManiSkill 另有 20% 機率換成均勻隨機動作 |
| a^T | 老師動作：a^T = μ_BC(s)，確定性、不加雜訊 |
| π | 學生 actor（確定性） |
| Q(s,a) | 兩個 critic 取小：Q = min(Q₁, Q₂) |
| Q'(s,a) | target critic（同樣取 min） |
| ã | TD3 target 動作：ã = clip(π'(s') + clip(ξ, −c, c))，ξ ~ N(0, 0.2²)，c = 0.5 |
| γ | 折扣：ManiSkill 0.9、Fetch 0.98 |
| H | episode 長度（50） |
| t | episode 內的步數，0 ≤ t < H |
| p | E1 每一步由老師執行的機率 |
| x | 一個 probe episode 最後一步是否成功（0／1） |
| s̄ | x 的 EMA |
| q(s) | IBRL soft 讓老師執行的機率 |
| T | IBRL soft 的溫度（0.2） |
| h | JSRL 的老師前綴長度（步） |
| M, M_best | JSRL 組合策略成功率的移動平均、以及目前最佳值 |
| τ | JSRL 容忍度（0.2） |
| λ₁, λ₂ | LQBC 的 RL 項和 BC 項權重（都是 1） |
| N^T | 老師實際執行的環境步數 |
| N^Q | 老師被呼叫的總次數（執行＋BC 標籤＋TD target bootstrap） |
| L5 | 最後 5 次評估的平均成功率 |
| θ | 「到達門檻」的成功率（§5） |

---

## 3. 方法

所有方法共用同一個 TD3 學習器、同一份 demo（同樣的放法）、同一個探索設定；只改「誰執行」和「老師怎麼進 loss」。

| 組 | 誰執行 | 老師怎麼用 | N^Q | 程式 | 角色 |
|---|---|---|---|---|---|
| **E1**（ours） | 每步以 p 給老師，否則學生；每 5 個 episode 有 1 個 probe（只用學生） | 只有執行；TD target 標準 | = N^T | ✅（ManiSkill `e1`；Fetch exp3 `E1`） | 實驗組 |
| **E1-nf** | 同 E1，但 probe 不加雜訊（`--probe-noise-free`） | 同上 | = N^T | ⚠️ 要加 arm | 實驗組（D4） |
| **LQBC** | 永遠是學生 | 每個到過的狀態都問老師拿標籤，Q-filter 篩過才 BC | 每一步 | ✅（ManiSkill `lqbc`；Fetch `bc_eq`） | Q-filter 組 |
| **LQBC-noQ** | 永遠是學生 | 標籤全收（不篩） | 每一步 | ⚠️ 要加 arm（`--bc-filter-mode random --bc-accept-prob 1.0`） | **Q-filter 對照** |
| **IBRL soft** | 以 q(s) 給老師 | 執行＋TD target bootstrap | 每一步＋每列 critic 更新 | ✅ | Q-filter 組 |
| **JSRL** | 前 h 步老師，之後學生 | 只有執行；h 照課程縮短 | = N^T | ❌ 要實作 | 對照組 |
| **A0** | 永遠是學生 | 不用老師（demo 照樣在 buffer） | 0 | ⚠️ 要加 arm | 下限 |
| E1-QB（選配，D6） | 同 E1-nf | 執行＋IBRL hard bootstrap | N^T＋每列 critic 更新 | ✅（`d_e1_hboot_nf`） | 實驗組 |

### 3.1 E1

```latex
\bar s \leftarrow (1-\alpha)\,\bar s + \alpha\,x,\qquad p = p_0\,(1-\bar s),\qquad p_0 = 0.6,\ \alpha = 0.02
```

- x：probe episode 最後一步是否成功；s̄：x 的 EMA；p：非 probe episode 裡每一步交給老師的機率。

### 3.2 LQBC

```latex
L(\pi) = -\lambda_1\,Q(s,\pi(s)) + \lambda_2\,\mathbf 1\!\left[Q(s,a^T) > Q(s,\pi(s))\right]\lVert \pi(s)-a^T\rVert^2,\qquad \lambda_1=\lambda_2=1
```

- 指示函數 1[·] 就是 Q-filter；LQBC-noQ 把它換成常數 1。

### 3.3 IBRL（soft, T = 0.2）

```latex
q(s) = \sigma\!\left(\frac{Q(s,a^T)-Q(s,a^L)}{T}\right),\qquad
y = r + \gamma\,Q'(s',a^*),\quad a^* \in \{\tilde a,\ a^T(s')\}\ \text{（同樣用 } \sigma((Q'(s',a^T)-Q'(s',\tilde a))/T) \text{ 抽）}
```

- σ：sigmoid；hard 版把抽樣換成 argmax。和論文的差別：TD3 兩個 critic（沒有 RED-Q ensemble）、actor 沒有 dropout。

### 3.4 JSRL（新寫；依原論文修正）

```latex
a_t = \begin{cases} a^T(s_t) & t < h \\ a^L(s_t) & t \ge h \end{cases},\qquad
h \in \{H, \tfrac{9H}{10}, \dots, \tfrac{H}{10}, 0\}
```

- **推進規則**：M ＝ 組合策略（老師前綴＋學生）訓練 episode 最後一步成功率的移動平均。若 M ≥ (1 − τ)·M_best，就換到下一個（較短的）h；M_best = max(M_best, M)。M_best 的初值是 h = H 那一段（等於老師自己）的 M。τ = 0.2，10 段（AEG 附錄的設定）。
- **最少停留**：每一段至少 50k 環境步（ManiSkill）／10k 步（Fetch），避免一開始就連跳好幾段。（提案，D7）
- **訓練資料**：整條軌跡（含老師前綴）都進 replay，actor 和 critic 照常更新，和 E1 一樣（原論文也把整條軌跡放進資料集）。
- ManiSkill 的 256 個環境同步 reset（`ignore_terminations=True`），所以所有環境共用同一個 t，實作簡單（S1 要確認）。

### 3.5 A0

TD3＋demo 在 buffer，不用老師：量「老師比 demo 多帶來什麼」。

---

## 4. 設定

### 4.1 共同設定

| 項目 | 設定 | 狀態 |
|---|---|---|
| 獎勵 | Sparse（任務成功） | ✅ 已定 |
| Demo | 每個任務一份：訓練 BC 老師，同時給學生（放法見 D1）；25% 和 50% 兩組用**同一份** | D1、D2 |
| 老師 | 凍結的 BC policy，確定性，線上查詢，執行時不加雜訊 | ✅ 已定（程式已是如此） |
| 學生探索 | 同一個任務內所有方法相同。Fetch：高斯 σ = 0.1；ManiSkill：高斯 σ = 0.15＋20% 隨機動作 | D3 |
| 學習器 | 各任務沿用現有 TD3 超參數；同任務所有方法同一個網路 | ✅ 已定 |
| 評估 | 只用學生、確定性、不用老師；**episode 最後一步**的成功率 | D10 |
| Seeds | pilot：seed 0；正式：0、1、2 | D11 |
| 運算 | 只用 GPU 1；CPU 綁 `taskset -c 0-9`；同時最多 3 個 ManiSkill run | ✅ 已定 |

### 4.2 各任務

| 任務 | 環境／episode | Demo | 學習器、步數 | 評估 | 狀態 |
|---|---|---|---|---|---|
| StackCube-v1 | ManiSkill3，state 48 維，`pd_ee_delta_pos` 4 維，50 步 | 官方 `rl` demo 200 條（已抽出） | TD3、LayerNorm critic、256×256、γ 0.9、lr 3e-4、256 envs、UTD 0.125、batch 256；3M | 每 50k 步、128 episodes | 50% 老師有（45.9%）；25% 要重訓 |
| FetchPush-v2 | Gymnasium Robotics，50 步，HER（final） | `DemoQuality/FetchPush-v2_expert.pkl`，100 條 | TD3、2 critic 256×2、γ 0.98、batch 1024；1M（D9） | 每 5k 步、25 episodes | 要寫 Fetch BC |
| FetchSlide-v2 | 同上 | `Main/FetchSlide-v2.pkl`，100 條（53% 成功） | 同上；1M | 同上 | 要先註冊任務；BC 可能到不了 50% |
| LiftPegUpright-v1 | ManiSkill3，50 步；成功＝棍子離直立 0.08 rad 內、中心高度離 0.12 m 在 5 mm 內 | 官方 demo（有沒有、control mode 要查） | 同 StackCube；3M | 同 StackCube | 先 pilot |

LiftPegUpright 的成功不要求夾著、也不要求靜止，所以一定要看最後一步的成功，不能看「曾經成功」。

### 4.3 BC 老師：統一規格（四個任務 × 25%／50%，共 8 個）

**原則**：四個任務的老師用**同一個網路、同一個訓練 recipe、同一個挑選流程、同一個 JSON 格式**；只有「檔案容器」跟著各 codebase 的 loader 走（ManiSkill `.pt`，Fetch `.npz`）。兩個容器裡裝的是同一個數學函數：

```latex
\mu_{BC}(s) = a_{\max}\,\tanh\!\big(W_4\,\mathrm{ReLU}(W_3\,\mathrm{ReLU}(W_2\,\mathrm{ReLU}(W_1 z + b_1)+b_2)+b_3)+b_4\big)
```

- z：網路輸入。ManiSkill：z = s（原始 state，和現有 `bc_demos200.pt` 一樣不正規化）。Fetch：z = clip((o − m_o)/σ_o, ±5) ⊕ clip((g − m_g)/σ_g, ±5)，o 是 observation、g 是 desired goal，m、σ 是**用 demo 算出來**的平均和標準差（存在 `.npz` 的 `obs_*`、`goal_*` 欄位，clip 值照 `configs/<task>.yaml` 的 normalizer 設定）。
- W₁…W₄、b₁…b₄：3 個 1024 寬的隱藏層（IBRL 的 state BC）；a_max：動作上限（1.0）。
- 為什麼不硬做成同一種檔案：Fetch 的 `repro.teacher.Teacher` 刻意用 NumPy 在 CPU 上跑（查老師不會動到學生的 GPU／RNG），ManiSkill 的 `FrozenTeacher` 在 GPU 上；兩個 loader 都已經跑過很多實驗，只要改一個地方（下面 P6b），不用重寫。

| 項目 | 統一設定 |
|---|---|
| 網路 | MLP 3×1024、ReLU、tanh 輸出；dropout 0.5 **只在訓練時**（推論關掉，所以 Fetch 的 NumPy forward 不需要 dropout） |
| Loss | MSE：‖μ_BC(s) − a_demo‖² 對動作維度加總、batch 平均 |
| 最佳化 | Adam lr 1e-4、batch 256、grad-norm clip 100、200k 步、BC seed 1 |
| Demo | **只用成功的 episode**（IBRL 的做法）；同一份之後也給學生（D1）。StackCube：官方 `rl` 200 條；LiftPegUpright：官方 demo（S2 查 control mode）；FetchPush：`DemoQuality/FetchPush-v2_expert.pkl`；FetchSlide：`Main/FetchSlide-v2.pkl` 裡成功的那約 53 條（D12） |
| 快照 | 1k–20k 步每 1k 存一次，之後每 10k 存一次（BC 很快就超過 25%） |
| 篩選 | 每個快照用 128 個 episode（ManiSkill 用 eval seed 20000；Fetch 用 `scripts/eval_teachers.sh` 和該任務的 eval bank） |
| 確認 | 最接近 25% 和 50% 的前 3 個候選，用 512 個 episode、eval seed 90000 再測一次 |
| 接受 | 最後一步成功率在 25 ± 5% 和 50 ± 5% 以內；同時記錄 success once |
| 檔名 | `teachers/<task>_bc25.{pt,npz}`、`teachers/<task>_bc50.{pt,npz}`，task ∈ {stackcube, liftpeg, fetchpush, fetchslide} |
| JSON（同名 `.json`，四個任務欄位一樣） | `kind: "bc_ibrl"`、`task`、`env_id`、`control_mode`、`obs_dim`、`act_dim`、`input_normalizer`（none／demo_welford）、`arch`、`recipe`、`demo_file`、`demo_sha256`、`num_demos`、`bc_step`、`success_at_end`、`success_once`、`eval_episodes`、`eval_seed`、`git_commit`、`created_at_taipei` |

**2026-12-13 20:55 組內決定**：老師訓練盡量照 IBRL；FetchPush 用 `DemoQuality/FetchPush-v2_expert.pkl`；強度用 BC 快照調（D2 定案）；Fetch 也用 3×1024（改 `repro/teacher.py` 前先告知 Fetch 負責人）；LiftPegUpright 延後，先做 StackCube、FetchPush、FetchSlide；FetchSlide 的退路規則（D12）晚點再定，不影響老師訓練。

到不了 50% 時（FetchSlide 很可能）：記錄最高值，照 D12 決定。現有的 `slide_medium.npz`（SPReD-E 老師 32%）、`stackcube_18pct.pt` 等 RL 老師不在 exp5 使用。

#### 4.3.1 S2 結果（2026-12-13 22:45，3080 Ti server，`runs/exp5-teachers/<task>/`）

成功率＝老師單獨、確定性、episode 最後一步成功；確認用 512 episodes（ManiSkill eval seed 90000；Fetch reset seed 990000 起），篩選用 128 episodes。

| 老師 | 快照（BC 步數） | 最後一步成功（512） | 曾經成功（512） | 篩選（128） | 判定 |
|---|---|---|---|---|---|
| `teachers/stackcube_bc25.pt` | 19k | 0.219 | 0.297 | 0.250 | ✅ 25 ± 5 |
| `teachers/stackcube_bc50.pt` | 140k | 0.467 | 0.557 | 0.500 | ✅ 50 ± 5 |
| `teachers/fetchpush_bc25.npz` | 10k | 0.250 | 0.285 | 0.250 | ✅ 25 ± 5 |
| `teachers/fetchpush_bc50.npz` | 110k | 0.508 | 0.555 | 0.500 | ✅ 50 ± 5（200k 也是 0.508，依事先的規則取較早的快照） |
| FetchSlide | 最高：篩選 0.102（160k）；確認最高 0.051（20k） | — | 確認最高 0.105 | — | ❌ 兩個目標都沒有快照，未寫出老師 |

讀法：
- 兩個任務的 BC 都在約 50% 停住（StackCube 0.43–0.51、FetchPush 0.47–0.60，篩選值），50% 老師等於 IBRL 那種「BC 最好的 checkpoint」；StackCube 的 0.467 和 Part A（同一份 200 條 demo）的 0.459 一致。
- 確認值普遍比篩選值低（例如 StackCube 19k：0.250 → 0.219）。推測是挑選偏誤：候選本來就是篩選時「剛好最接近目標」的快照，128 episodes 的誤差約 ±4 pp。之後可把 `--candidates` 調大；這次照事先的規則採用，不事後換快照。
- 「曾經成功 − 最後成功」：StackCube 約 8–9 pp，FetchPush 約 3–5 pp（BC 老師多半是沒做到，而不是做到又弄壞）。
- FetchSlide：只有 53 條成功 demo，BC 最後一步成功率約 2–5%（512 eps 確認），D12 的「< 15%」區間。要不要跑、怎麼跑等全組決定 D12。

---

### 4.4 FetchPush 的學生設定（2026-12-15 定案，和 StackCube BC-50 那次一致）

D1 定案：**demo 也預先放進學生的 replay**（IBRL 的做法），兩個任務都一樣。種子改成 **4 個（0–3）**，和 StackCube 一致。

| 項目 | FetchPush（`experiments/exp5_fetch.py`、`scripts/exp5_fetch.sh`） |
|---|---|
| 組別 | E1（EMA linear）、Live Q-filter BC、IBRL soft（T = 0.2）、JSRL curriculum；A0 選配（`--arms ...,a0`） |
| 老師 | `teachers/fetchpush_bc50.npz`（50.8%），之後 `fetchpush_bc25.npz`（25.0%） |
| Demo | `DemoQuality/FetchPush-v2_expert.pkl` 裡最後一步成功的 episode（100 條、5000 列）＝訓練 BC 老師的同一份 |
| Demo 怎麼進去 | 新選項 `repro.run_exp2 --no-fixed-demos --preload-demos <pkl>`：開始前把這些列寫進學生的 online replay（episode id 為負數、不做 HER），並用它們初始化 normalizer。SPReD 原本的固定 demo buffer（`Main/FetchPush-v2.pkl`、每次更新抽 128 筆）**不使用** |
| 設定檔 | E1、IBRL、JSRL、A0：`configs/exp2/serial.yaml`；LQBC：`configs/exp2/serial-imitate-eq.yaml`（λ₁ = λ₂ = 1，BC 標籤＝學生到過的狀態上的老師動作，Q-filter 用 min(Q₁, Q₂)） |
| 學習器 | TD3、2 個 critic、γ 0.98、batch 1024、HER（final）、探索高斯 σ = 0.1，所有組相同 |
| 步數 | 1M（D9）；每 5k 步評估 25 個 episode |
| 同時跑 | 最多 10 個 serial worker（`--max-concurrent`），CPU 綁 0–9；GPU 1 |

兩點要寫進限制：
- **warmup 不算預先放的 demo**（2026-12-15 修正）：Fetch 的 warmup 原本以 replay 列數計（`replay_rows_including_her` > 10240），會把預先放的 5000 列算進去、讓更新提早到約第 2.6k 步。改成只算線上收集的列（`ready_for_update(..., preloaded_rows)`），更新和沒有 demo 時一樣約在第 5.1k 步開始；這和 StackCube 一致（ManiSkill 的 `--learning-starts 10000` 只算環境步）。
- **demo 會被擠出 replay**：replay 是 1M 列的 FIFO，每個環境步寫 2 列（原本＋HER），所以 demo 大約在第 50 萬個環境步後被擠掉。StackCube 的 replay 也是 1M 列 FIFO（每步 1 列），demo 大約在第 100 萬步後被擠掉。兩個任務都是「預先放進去、照 FIFO 自然淘汰」，沒有另外保留。

## 5. 判讀標準（事先定好，跑完不改）

**到達門檻 θ**：StackCube 0.6、FetchPush 0.9；FetchSlide 和 LiftPegUpright 在 pilot 關卡（S4）訂好、**寫進本檔後**才跑正式。

**「A 贏 B」**（同一任務、同一老師，seed 配對）：
1. 至少 2/3 個 seed 滿足：A 到 θ 的步數 ≤ 0.8 × B 的步數（B 沒到 θ 而 A 到了也算），**或** L5(A) − L5(B) ≥ 0.05；
2. **而且**沒有任何一個 seed 的 L5(B) − L5(A) > 0.05。
兩個方向都不成立就是「打平」。

**「Q-filter 有用」**（任務 × 老師強度）：LQBC 贏 LQBC-noQ。IBRL 這邊不另跑對照：只在 StackCube 50% 老師時拿 exp4 Part A 的 `d_r80`（80% 隨機給老師、不用 Q；當時也是 45.9% BC 老師＋200 demo）當參考，其他設定不下結論。

**Q-filter 準確率**：在存下的 checkpoint（25%、50%、100% 訓練進度）上抽 N = 512 個狀態，從每個狀態分別執行 a^T 和 π(s) 一步，之後都交給學生（確定性）跑完 episode，得到折扣回報 G^T、G^π。

```latex
\text{acc} = \frac{\#\{\operatorname{sign}(Q(s,a^T)-Q(s,\pi(s))) = \operatorname{sign}(G^T - G^\pi)\}}{\#\{G^T \ne G^\pi\}},\qquad
\text{tie} = \frac{\#\{G^T = G^\pi\}}{N}
```

- sparse 下平手（G^T = G^π，例如兩邊都失敗）很多，所以平手比例要另外報。
- H1 成立的條件：每個任務的 acc 隨訓練進度上升，而且 25% 進度時的 acc < 100% 進度時的 acc（3 seeds 平均）。

**H2**：25% 老師的「LQBC − LQBC-noQ 的 L5 差」大於 50% 老師的。**H3**：25% 老師下 E1 對 IBRL 的結果（贏／打平／輸）比 50% 老師下好，或一樣但 L5 差距更大。**H4**：StackCube 50% 老師 IBRL 贏 E1，且 E1-QB 和 IBRL 打平或贏。

---

## 6. 實驗矩陣、步驟、時間

### 6.1 每個任務

| 組 | 25% 老師 | 50% 老師 | 正式 run 數 |
|---|---|---|---|
| E1（或 E1-nf，D4 決定） | 3 seeds | 3 seeds | 6 |
| LQBC | 3 | 3 | 6 |
| LQBC-noQ | 3 | 3 | 6 |
| IBRL soft | 3 | 3 | 6 |
| JSRL | 3 | 3 | 6 |
| A0 | 3（和老師無關） | | 3 |
| E1-QB（選配） | 3 | 3 | 6 |

基本 33 個／任務（含 E1-QB 39 個）。Pilot：seed 0、1M 步、50% 老師，跑上面每一組加 E1-nf、IBRL hard（約 9 個 run）。

### 6.2 步驟

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S0 | 全組確認 §7 的決策，結果寫回本檔 | D1–D7 都定下來 |
| S1 | 程式：§8 的缺口；CPU 測試（GPU 藏起來） | `run_maniskill_compare.sh test`、`run_fetchpush_ibrl_compare.sh test` 全過；JSRL 有單元測試（h 的切換、推進規則、最少停留） |
| S2 | 每個任務訓練 BC、挑 25%／50% 老師；LiftPegUpright 先查 demo 和 control mode | 兩個老師都在 ±5 pp 內（512 eps）；`.json` 齊全 |
| S3 | Smoke：每組 100k 步 | run 完成、有評估、沒有 NaN、老師比例合理（E1 的 p 有在動、JSRL 的 h 有記錄、LQBC 接受率在 0–1 之間） |
| S4 | Pilot（1M、seed 0、50% 老師） | A0 接近 0；不是所有方法都 0，也不是全部 > 0.9；θ 訂好 |
| S5 | 正式（3 seeds、兩個老師） | 全部 completed；status 檔每一步有紀錄 |
| S6 | Q-filter 準確率診斷（CPU 或 GPU 1，依實作） | 每個任務 × 老師 × 進度點都有 acc 和 tie |
| S7 | 成果：`results/exp5/<task>/summary.md`＋圖表；`results/README.md` 加 exp5 一節 | 照 AGENTS §4、§5 的格式 |

### 6.3 預計時間（只用 GPU 1）

| 順序 | 任務 | 正式 run | 每個 run | 估計 | 開跑前的關卡 |
|---|---|---|---|---|---|
| 1 | StackCube | 33（＋6 E1-QB） | 3M | 約 7–8.5 h（3M 約 38 min、同時 3 個；4070 Ti 實測） | JSRL 寫好測好；25% 老師 |
| 2 | FetchPush | 33 | 1M | 約 6–8 h（CPU 受限，≤ 16 個同時） | Fetch BC；兩個老師都在 ±5 pp |
| 3 | FetchSlide | 33 或 18 | 1M | 約 4–8 h | D12 |
| 4 | LiftPegUpright | 33 | 3M | 約 7–8 h | demo 可用；pilot 過關 |

Pilot 每個任務約 1 h。3080 Ti 上的時間要在 pilot 重測。

---

## 7. 待確認的決策（S0 要全組定案）

前 7 項會直接影響結果，**一定要在 S1 前定**。「提案」是我的建議。

| # | 決策 | 選項 | 提案 |
|---|---|---|---|
| D1 | Demo 怎麼給學生 | (a) 各 codebase 原生做法：ManiSkill 預先放進 replay、Fetch 每次更新固定抽 128 筆 demo；(b) 兩邊都改成「預先放進 replay」（Fetch 要改 `repro/`） | (a)。同一任務內所有方法一致就能公平比較；跨任務不直接比數字，差異寫進限制。要對齊再做 (b) |
| D2 | 老師強度怎麼調 | BC 快照／demo 數量 | 快照（buffer 裡的 demo 兩組完全一樣） |
| D3 | 探索雜訊 | 每個任務沿用原設定／全部統一 | 每個任務沿用，同任務所有方法相同 |
| D4 | E1 的 probe 要不要加雜訊 | 加／不加／pilot 兩個都跑 | pilot 兩個都跑，較好的當正式 E1，兩個都報 |
| D5 | IBRL 版本 | soft／hard／都跑 | 正式只跑 soft；hard 只在 pilot |
| D6 | 要不要 E1-QB | 要／不要 | StackCube 要（測 H4）；其他任務看 pilot |
| D7 | JSRL 細節 | 課程依據；最少停留 | 照 §3.4：組合策略成功率的移動平均、10 段、τ = 0.2、最少停留 50k／10k 步 |
| D8 | 加 LQBC-noQ | 要／不要 | 要。沒有它就回答不了主問題（§0 #7） |
| D9 | FetchPush 長度 | 500k／1M | 1M，給 25% 老師的組別空間 |
| D10 | 成功率指標 | 最後一步／曾經成功 | 最後一步（success once 也記錄） |
| D11 | Seeds | 3／5 | 3；兩方法差距在 1 SD 內才加 seed |
| D12 | FetchSlide 要不要跑 | 依 BC 結果 | BC 最高 ≥ 40%：兩個強度；15–40%：只跑一個強度；< 15%：不跑 |
| D13 | 機器與命名 | 3080 Ti server／lab-1011（4070 Ti）；`.env` 的 GPU UUID；W&B project／group；輸出路徑 | 先定一台。run 名稱 `<task>-<teacher>-<arm>-s<seed>`（例：`stackcube-bc25-lqbc-s0`）；W&B project `exp5-<task>`；原始資料 `runs/exp5-<task>/` |

---

## 8. 程式缺口（S1 的工作）

| # | 檔案 | 要做的事 | 用 GPU？ |
|---|---|---|---|
> 2026-12-13 21:35 更新：老師在 **3080 Ti server**（GPU 1 = `GPU-55c00979-...`）訓練和挑選，實驗可以在 lab-1011 跑；`scripts/exp5_teachers.sh` 兩台的 GPU 1 都接受，兩台的 GPU 0 都拒絕。老師 JSON 記錄 `train_machine`、`eval_machine`。StackCube 老師換機器後，ManiSkill 的 GPU 物理可能有些微差異（推測），實驗機器上要用 512 episodes 再驗一次成功率。`CLAUDE.md` 的 GPU 段落目前只寫 lab-1011，要不要補 3080 Ti 由全組決定。
>
> 2026-12-13 21:30 更新：老師程式完成（尚未 commit）：`experiments/bc_teacher_common.py`、`experiments/bc_teacher.py`（P1、P6）、`experiments/pick_bc_teacher.py`（P2）、`repro/teacher.py` 讀任意層數（P6b）、`scripts/exp5_teachers.sh`、`experiments/test_bc_teacher.py`（9 個 CPU 測試，含 FetchSlide 迷你端到端）。StackCube 沿用已抽好的 200 條 demo，不需要 P3；P3 只在 LiftPegUpright 恢復時才要做。
>
> 2026-12-13 20:35 更新（dev @ 06dab51）：P4（JSRL，兩個 codebase）和 P7（FetchSlide 註冊）隊友已完成（`repro/jsrl.py`、`docs/jsrl_baseline.md`、`configs/fetchslide.yaml`、`repro/eval-bank-slide.json`）。

| # | 檔案 | 要做的事 | 用 GPU？ |
|---|---|---|---|
| P1 | `experiments/bc_teacher.py`（新，取代 `maniskill_bc.py` 給 exp5 用） | 一個指令訓練四個任務的 BC（§4.3）：`--task`、ManiSkill／Fetch 兩個 backend、快照存檔；`maniskill_bc.py` 保留不動（Part A 用過） | 訓練要（使用者跑；Fetch 可 CPU） |
| P2 | `experiments/pick_bc_teacher.py`（新） | 掃快照（128 eps）→ 候選 512 eps 確認 → 寫 `teachers/<task>_bc25/50.*`＋統一 JSON | ManiSkill 評估要；Fetch 走 CPU |
| P3 | `experiments/maniskill_demos.py`、`scripts/run_maniskill_compare.sh` | `demos` 支援 `--env-id`、`--control-mode`（下載路徑不再寫死 StackCube）；LiftPegUpright 的 demo 轉 control mode | 轉換要 |
| P4 | ~~JSRL~~ | ✅ 已完成。剩下：容忍度用 0.1（隊友實作）還是 0.2（本計畫原提案），要在 D7 定；見 §8.1 | — |
| P5 | `experiments/maniskill_compare.py` | 新 arm：`a0`、`e1_nf`、`lqbc_noq`；`e1qb` 用 `d_e1_hboot_nf` 的設定；`EXP5_ARMS`；老師 25／50 的切換 | 否 |
| P6 | `experiments/bc_teacher.py` 的 Fetch backend | demo → 只取成功的 → 用 demo 算 normalizer → 存成 `.npz`（`l1..l4`＋`obs_*`、`goal_*`） | 否 |
| P6b | `repro/teacher.py` | `LAYERS = ('l1','l2','l3')` 寫死 2 個隱藏層 → 改成讀 `l1..lN`（舊的 3 層檔案照樣能讀）；加測試 | 否 |
| P7 | ~~FetchSlide 註冊~~ | ✅ 已完成 | — |
| P8 | Fetch 端（`exp3_adaptive.py`、`jsrl_compare.py`、`repro/run_exp2.py`） | **D1 的關鍵**：`jsrl_compare.py`、`exp3_adaptive.py` 都強制 `--no-fixed-demos`。exp5 要「demo 也給學生」，就要讓 E1、IBRL、LQBC、JSRL、A0 在有 fixed demos 的路徑上都能跑，並確認那條路徑的 collector（parallel／serial）。另加 A0、LQBC-noQ arm | 否 |

### 8.1 JSRL 實作要注意的地方（讀 `repro/jsrl.py` 的結果）

- 課程用**訓練 episode 的回報**決定推進：若 m ≥ b − 0.1·|b| 就縮短前綴（m＝這個 window 的平均回報，b＝之前最好的）。
- sparse 下如果回報一直不變（ManiSkill 一直 0；Fetch 一直 −50），這個條件**每次都成立**，前綴會每個 window 縮一次，與學生有沒有學會無關（`docs/jsrl_baseline.md` 也寫了這點）。ManiSkill 一個 round 就有 256 條 episode，大約 10 個 round（約 128k 步）前綴就到 0。FetchSlide 結果裡 JSC 的老師比例只有 6.2%，和這個現象一致（推測）。
- 不一定是 bug（這是隊友事先定好、也寫在文件裡的設計），但會影響 JSRL 和 E1 的比較。建議 smoke 時畫出 h 隨步數的變化，pilot 前全組決定要不要加最少停留步數（D7）。
| P9 | `experiments/qfilter_accuracy.py`（新） | §5 的準確率診斷：存／回復模擬器狀態、分岔 rollout | ManiSkill 要；Fetch 可 CPU |
| P10 | `experiments/exp5_results.py`（新） | 統一的畫圖和表：曲線、L5、到 θ 的步數、N^T、N^Q、最後老師比例、勝負表、acc 曲線 | 否 |

---

## 9. 分工（Owner 待填）

| 工作 | 內容 | 依賴 | Owner |
|---|---|---|---|
| A. 老師 | P1、P2、P3、P6；所有任務的 25%／50% 老師；LiftPegUpright demo 檢查 | D1、D2 | |
| B. JSRL＋新 arm | P4、P5、P8 的 JSRL／A0／noQ；CPU 測試；smoke | D7、D8 | |
| C. ManiSkill runs | StackCube、LiftPegUpright 的 smoke、pilot、正式 | A、B | |
| D. Fetch runs | P7；FetchPush、FetchSlide 的 smoke、pilot、正式 | A、B | |
| E. 分析與簡報 | P9、P10；`results/exp5/`；簡報 | C 或 D 的第一批結果 | |

一次只能用一張 GPU，所以 C 和 D 共用一個排程；D 大多吃 CPU，VRAM 夠時可以和 C 重疊（CPU 合計 ≤ 55%）。

---

## 10. 目前已知的結果（exp4，供假設參考）

| 實驗 | 設定 | 結果 |
|---|---|---|
| C2 | FetchPush，18% RL 老師，無 demo，3 seeds × 500k | E1 到 0.9：238k；IBRL soft 322k、hard 438k；E1 用的老師較少 |
| C3 | FetchPush，54% 老師，同樣老師查詢預算 | IBRL 40k 步就用完 E1 的預算；E1 到 0.9：207k vs IBRL soft 407k |
| C5 | StackCube，13.9% RL 老師，無 demo，3 seeds × 3M | L5：LQBC 0.944、E1 0.922、IBRL soft 0.902；N^T：E1 0.81M vs IBRL 1.31M |
| C6 | StackCube，E1 老師段落 2、3、geo2 | 沒有穩定比段落 1 好 |
| Part A／§13 | StackCube，45.9% BC 老師，200 demo 預先放進 buffer | IBRL 0.95–0.97 vs E1 0.84；E1-QB 500k 時 0.83–0.88，追上 IBRL |
| PokeCube | dense | E1 大輸 IBRL；之後只用 sparse |

注意：exp4 的老師是 RL（TD3／SPReD-E）快照，exp5 換成 BC 老師；兩種老師「爛的方式」不同（BC 在 demo 分布外才出錯），結論不能直接沿用。
