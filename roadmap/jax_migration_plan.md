# RLPD / AWAC-r JAX 遷移計畫

建立：2026-12-07。執行者：Claude。本檔是遷移期間的唯一工作依據；每完成一步就更新文末的「進度追蹤」與「決策紀錄」。對話被壓縮後，先讀本檔再繼續。

---

## 0. 背景與結論

### 問題（已實測確認）

- RLPD 每次真實互動要做 G=20 次 critic 更新。PyTorch eager 版每個 G20 trigger 約 130 ms，換算 **≈7.7–8.7 SPS**；正式 5 seeds × 1M 約需 160 小時。
- AWAC-r 每次互動 1 次更新，每次約 13.4 ms，換算 **≈67 SPS**；正式約需 21 小時。
- Profiler（2026-12-07，GPU1，合成 replay）：每個 RLPD trigger 約 5,300 個 CUDA kernel，GPU 實際運算時間只有約 14 ms（利用率約 11%），其餘都是 Python／ATen dispatch 與 kernel launch overhead。CPU 抽樣加正規化約佔 5%；先前試過的「一次搬完 H2D」「只 compile forward」只有 0.95–1.15×。
- 結論：要大幅加速，必須把**整個更新步驟（forward + backward + optimizer + target update）編譯並融合**。官方 RLPD 本身就是 JAX，而且在一次 `jax.jit` 裡跑完 G 次更新。

### 為什麼在現有 repo 上改，而不從原始 SPReD repo 重寫

1. **難重現的價值在「決策與證據」，不在程式碼。** S1 已逐項釐清 paper／main／supplement 的衝突（lambda1、tau、HER reward 時序、HER-row warmup、bootstrap、Q-filter 分母、AWAC／RLPD 轉用假設），結果記錄在 `configs/fetchpush.yaml`、`repro/protocol.yaml`、`repro/fidelity-gaps.md`。重寫也必須沿用這些決策，等於重做一次。
2. **核心 runtime 已抽查過，品質可用。** HER、normalizer 更新順序與作者 `Standard_test.py:120–170` 逐行一致；環境狀態保存／還原、RNG 隔離、atomic checkpoint、counter 驗算都很嚴謹。缺點是寫法太擠（分號串成一行），`train.py` 和 `parallel_train.py` 有大量重複，以及約 2,100 行只用過一次的驗收工具。這些可以清理，不需要重寫。
3. **現有程式碼是驗證新程式碼的 oracle。** 保留 torch 版 RLPD／AWAC 當參考，可以做「同權重、同 batch、單步更新」的跨框架數值比對，這是最強的正確性證據。從零重寫就沒有這個參照。
4. 原始 SPReD repo 已經在這裡（初始 commit `4a94e99` = 作者 main），官方 RLPD 原始碼固定在 `artifacts/s1/sources/rlpd/`，RLKit／AWAC 在 `artifacts/s1/sources/awac/`，不需要另外提供。

## 1. 範圍

**要做**

- RLPD：用 JAX/Flax/Optax 重新實作，結構貼近官方 `sac_learner.py`（一次 jit 跑完 G20 critic 更新、actor 更新、temperature 更新）。
- AWAC-r：用 JAX 重新實作，語義與現行 torch 版（RLKit 移植＋持續 resample）相同，每次互動呼叫一次 jit。
- 讓 runtime（RNG、checkpoint、manifest）不再綁定 torch，兩種 backend 可並存。
- 新實驗版本號、重新驗收這兩個方法（單元測試、精確 resume、20k short run）。
- 遷移完成並通過驗收後，清理 repo（見 §6，刪除前先給使用者確認）。

**不做**

- SPReD-E／TD3／Q-filter 維持 torch（SPReD-E 直接使用作者 `SPReD.py`，換掉會失去作者原碼依據；這三個方法也不是瓶頸）。
- 不改任何演算法數值：G20、10 critics、LayerNorm、128:128、gamma、tau、LR、batch、AWAC beta、896:128、warmup、loss 定義全部不動。
- 不啟動 S4 正式 25 runs。
- 不使用 GPU0；只用 `.env` 指定的實體 GPU1。

## 2. 不可違反的約束

1. **受保護檔案不刪、不改內容**（除非使用者另外要求）：`README.md`、`current_issue.md`、`reproduction_plan.md`、`requirements.txt`、`.env`、`.env.example`。作者原始 tracked 檔案（`SPReD.py`、`Standard_test.py`、`Stacking_test.py`、`Demonstrations/`、`.ipynb_checkpoints/`、`image.png`）也不動。
2. 只在新 branch `wip/jax-learners` 上工作，每個階段完成後 commit 一次（須使用者確認本計畫後才開始）。
3. 舊的 torch 版 S3 結果與新 JAX 版結果不混用，W&B 用不同的 group／version。
4. 數值差異要分類記錄：「跨框架浮點誤差」「RNG stream 不同」「演算法變更（禁止）」。不准用 `nan_to_num`、gradient clipping 或調參掩蓋問題。
5. 遇到「停止條件」時，停下來向使用者回報，不自行改走其他路線。

## 3. 技術設計

### 3.1 依賴

- 專案環境固定為 Python 3.8.20。支援 3.8 的最後一版大約是 `jax/jaxlib 0.4.13`（CUDA 12 + cuDNN 8.9 wheel）。torch 2.2.2+cu121 隨附 `nvidia-cudnn-cu12==8.9.2.26`，**可能**可以共存，需要實測。
- 搭配版本需實測確認：flax（約 0.7.x）、optax（約 0.1.7）。**不引入 tensorflow-probability／distrax**：tanh-Gaussian 的 log-prob 自己實作（數學上與官方 `TanhTransformedDistribution` 相同，torch 版已有穩定公式），並以數值測試與 tfp 版本比對（tfp 只裝在暫存環境做比對）。
- JAX process 設定 `XLA_PYTHON_CLIENT_PREALLOCATE=false`；評估是否設定 `XLA_FLAGS=--xla_gpu_deterministic_ops=true` 以利精確 resume（需測對速度的影響）。
- 先在**暫存的複製環境**驗證，通過後才更新正式 lock（`repro/requirements-reproduction.in`、`requirements.lock.txt`、`env-manifest.json`），並在 `deviations.md` 記錄。

### 3.2 Process 與 backend 隔離

- `launch.py` 每個 run 已經各開一個 worker process。RLPD／AWAC-r 的 worker **不初始化 torch CUDA**；deterministic 方法的 worker 不 import JAX。
- `runtime.py`：`rng_state`／`restore_rng`／`seed_all` 只處理 Python 與 NumPy，torch／JAX 的 RNG 交給 agent 的 `checkpoint_state()` 自己保存。`gpu_manifest` 依 backend 回報版本。
- `checkpoint.py`：改用 pickle（protocol 4）加 atomic replace 加 sha256，不依賴 `torch.save`。torch agent 的 `state_dict` 先轉成 CPU tensor，仍可 pickle。舊 `.pt` checkpoint 不需要能讀（新版本不從舊 checkpoint 續跑）。

### 3.3 資料路徑（分兩段，先求正確，再求更快）

- **階段 A（預設）：沿用 CPU replay 和 NumPy 抽樣，每個 trigger 只搬一次資料。** 一次抽出 G 組 minibatch（抽樣順序與現行 torch 版相同：每組先 online 再 demo），在 CPU 上正規化、交錯合併（demo 在偶數位，與官方 `combine` 相同），一次搬上 GPU，傳進一個 jit 函式。
  - 好處：抽到的 row id 與 torch 版**完全相同**，可以做逐步比對；sampling trace 的 hash 照舊記錄。
- **階段 B（只在 profile 顯示抽樣成為瓶頸時才做）：replay 放在 GPU 上，在 jit 內用 `jax.random` 抽樣，正規化也在 jit 內做（統計量當參數傳入）。** 這會改變 RNG stream，也會出現 float64→float32 的正規化差異，需要另開版本並記錄。

### 3.4 RLPD（`repro/agents/rlpd_jax.py`）

- Critic：`nn.vmap` 產生 10 個獨立 ensemble 成員，每層 Dense → LayerNorm（eps 1e-6）→ ReLU，3×256，Dense(1) 輸出。kernel 用 xavier_uniform，bias 為 0。與官方 `MLP(use_layer_norm=True, activate_final=True)` 加 `StateActionValue` 相同。
- Actor：3×256（activate_final），mean／log_std 兩個 Dense head，log_std clip 到 [-20, 2]，tanh 變換；eval 用 `tanh(mean)`。
- Temperature：參數為 `log_temp`，初值 1.0，target entropy 為 -2。
- `update`：一個 `jax.jit`，內部依序做 20 次 `update_critic`（每次：next action 取樣 → target 子集從 10 個中不放回抽 2 個 → min → 無 entropy backup → MSE → Adam → `optax.incremental_update` tau 0.005），再用**最後一組 minibatch** 做 actor 更新，接著做 temperature 更新。與官方程式碼的順序和 key split 方式一致。
- 檢查與診斷：jit 內計算 `isfinite(loss)` 和 `isfinite(grad_norm)` 的旗標及 Q 統計量，**每個 trigger 只做一次 host 讀取**；發現非有限值就停止並記錄 incident（與現行規則相同，但不再每個 round 都 sync）。

### 3.5 AWAC-r（`repro/agents/awac_jax.py`）

- 網路：actor 與 twin Q 都是 4×256 ReLU。初始化沿用 RLKit 的 `fanin_init`（現行 torch 版依 weight rows 計算 bound），輸出層 uniform（actor ±1e-3、critic ±3e-3），bias 為 0。
- Policy：`mean = tanh(MLP(x))`；log_std 與狀態無關，由可訓練的 logits 經 sigmoid 仿射到 [-6, 0]；用 Independent Normal（不是 tanh-transformed）。
- Optimizer：**torch `Adam(weight_decay=wd)` 是 L2 加進 gradient，不是 AdamW**，所以要寫成 `optax.chain(optax.add_decayed_weights(wd), optax.adam(lr))`。actor 的 wd 為 1e-4；兩個 critic 各自一個 Adam（wd 0）。
- 一個 jit 內完成：用更新前的參數一起計算 critic loss（sum over twin，mean over batch）與 actor loss（weights = softmax(A/β)·N，stop_gradient；A = min Q(s,a_data) − min Q(s,a~π)），依序做 critic 步、actor 步、target polyak。兩次 policy 取樣的 key 順序與 RLKit 相同。
- 資料：896 online ＋ 128 demo，可放回抽樣，**直接串接、不交錯**（與現行 torch 版相同）。

### 3.6 介面

- 兩個 JAX agent 實作與現行 `Agent` 相同的介面：`update(replay, demos, normalizer)`、`act`／`act_batch`（jit 編譯的 policy）、`checkpoint_state()`／`restore()`、`counters`、`last_metrics`、`last_sampling`。這樣 `train.py`、`parallel_train.py`、`evaluate.py` 幾乎不必修改。
- `agents/__init__.py` 依 YAML 的 `methods.<m>.implementation` 選擇 backend；`runtime-contract.json` 加入新的合法值。
- torch 版 `rlpd.py`／`awac.py` 移到 `repro/agents/reference_torch/`，只給測試做比對用，不再是可選的訓練 backend。

## 4. 驗證策略

1. **跨框架單步一致性（最重要）**：把 torch 版權重複製進 Flax 參數，給相同的 batch 和相同的取樣噪聲，比較 forward、loss、gradient、一次 Adam 更新後的參數，容許誤差約 rtol 1e-5、atol 1e-6。RLPD 要涵蓋完整一個 G20 trigger（逐 round 對齊 target subset 的 index），AWAC 要涵蓋一次更新（含 weight decay 和 softmax 權重）。
2. **語義測試**：counter（G20、actor／temperature 次數）、actor 使用最後一組 minibatch、demo 在偶數位交錯、target subset 不放回、AWAC weights 不帶 gradient、零 pretrain、log-prob 在 action ±1 附近仍有限、與 tfp 參考實作的數值比對。
3. **精確 resume**：連續跑 N 步，與「暫停、存檔、恢復後再跑 N 步」比較，參數、optimizer 狀態、PRNG key、replay digest、counter 都要相同。若 GPU 無法做到 bitwise 相同，要先證明輸入完全一致，再定義可接受的誤差，並寫入文件。
4. **舊測試不能壞**：`repro/test_s2.py` 中 SPReD-E／TD3／Q-filter 的部分照常通過；`test_parallel.py` 照常通過。
5. **速度**：同一個 profiler 腳本（`/tmp/claude-1009/s/189624572717/scratchpad/profile_rlpd.py` 的邏輯，正式版放 `repro/bench_learners.py`）量 trigger 時間；最後以 20k short run 的 late-run SPS 為準。

## 5. 階段

每個階段都要先達到「過關條件」才進下一階段；遇到「停止條件」就回報使用者。

### P0 依賴可行性（不動正式環境）
- 從 `.envs/spred-fetchpush` 複製一個暫存環境，在裡面安裝 jax/jaxlib 0.4.13 (cuda12) + flax + optax。
- 檢查：同一環境中 import torch 與 import jax 互不干擾；JAX 看得到 GPU1；cuDNN 版本沒有衝突；`uv pip check` 通過。
- **過關**：一個 jit 的 Dense+LayerNorm 前向／反向在 GPU1 上能跑；torch 的既有測試在該環境照常通過。
- **停止條件**：Python 3.8 找不到可共存的組合。此時回報替代方案（例如 JAX 方法改用獨立的 Python 3.10+ 環境，代價是偏離 S0 鎖定的 Python 版本），由使用者決定。

### P1 速度門檻 benchmark
- 寫最小版的 JAX RLPD learner 與 AWAC learner（只有 update，用合成資料），在 GPU1 上量時間。
- **過關**：RLPD trigger 時間 ≤ 25 ms（比現在快 5 倍以上），AWAC 更新 ≤ 3 ms。
- **停止條件**：達不到門檻，回報實測數字，討論是否改走 PyTorch CUDA Graph 或同時跑多個 seed。

### P2 Runtime 去除 torch 綁定
- 依 §3.2 重構 `runtime.py`、`checkpoint.py`、`gpu_manifest`、`implementation_manifest`（把新檔案納入 hash）。
- **過關**：既有 `test_s2.py` 全部通過；torch 方法的 checkpoint 存取與 resume 測試通過。

### P3 RLPD JAX 實作與驗證
- 實作 `agents/rlpd_jax.py`，torch 版移到 `reference_torch/`，撰寫 §4.1–4.3 的測試（`repro/test_jax_learners.py`）。
- **過關**：單步一致性、語義、resume 全部通過。

### P4 AWAC-r JAX 實作與驗證
- 同 P3，對象為 `agents/awac_jax.py`。

### P5 整合與 short run
- 更新 YAML 的 `implementation`／`experiment.version`（例如 `s3-parallel32-jax-v1`）、`runtime-contract.json`、正式 lock 檔、`env-manifest.json`。
- 用新的 run-root 跑 RLPD 與 AWAC-r 的 20k short run，再跑 10k+10k 的 resume 對照。
- **過關**：counter 與排程符合 `expected_counters`、沒有非有限值、W&B 正常、late-run SPS 有實際數字並寫入報告。
- 若 SPS 仍受抽樣限制，評估是否進入 §3.3 階段 B（需另開版本，並先告知使用者）。

### P6 文件
- 更新 `current_issue.md`（使用者同意更新內容）、`repro/deviations.md`、`repro/fidelity-gaps.md`（G08：RLPD 改用 JAX，更接近官方 runtime）、`repro/s2-implementation.md`、`repro/README.md`。
- 修正已知過時的描述：10M 估算改為每方法 5M；terminal 每 10 秒輸出一次。

### P7 清理（先列清單、經使用者確認才刪）
- 依 §6 分類每個檔案，輸出清單和理由，使用者確認後才刪除或移到 `archive/`。
- 刪除後重跑所有測試和 `--validate-only`。

## 6. 檔案處置原則（P7 用）

| 類別 | 例子 | 處置 |
|---|---|---|
| 受保護 | README.md、current_issue.md、reproduction_plan.md、requirements.txt、.env、作者原始檔 | 保留 |
| 訓練 runtime | train.py、parallel_train.py、replay.py、normalizer.py、data.py、env.py、evaluate.py、agents/、launch.py、config.py、logging.py、progress.py、vector_env.py、scripts/train.sh | 保留（可整理風格） |
| 被程式讀取的設定／證據 | configs/fetchpush.yaml、protocol.yaml、runtime-contract.json、eval-bank.json、env-manifest.json、lock 檔、data-manifest.json | 保留 |
| 歷史驗收工具 | s3.py、recover_s3.py、accept_s2.py、s1_checks.py、performance_check.py、scripts/check_s*.sh、resume_s3_recovery.sh | 列入清單，建議移到 `archive/` |
| 快取 | `.cache/`（triton、inductor） | 可刪（已被 git ignore） |

## 7. 風險

| 風險 | 對策 |
|---|---|
| Python 3.8 與 JAX 版本不合 | P0 先驗證，停止條件交給使用者決定 |
| 跨框架細節差異（初始化、LayerNorm、log-prob、Adam L2 與 AdamW 不同） | 單步一致性測試逐項比對 |
| GPU 非 deterministic，影響精確 resume | 測試 `xla_gpu_deterministic_ops`；不行就明確界定誤差範圍 |
| torch 與 JAX 爭用 GPU 記憶體 | 分開 process，並關閉 JAX 預先佔用 |
| 速度達不到期望 | P1 門檻；late-run 實測；必要時才做階段 B |

---

## 進度追蹤

- [x] P0 依賴可行性（2026-12-07）：jax/jaxlib 0.4.13+cuda12.cudnn89、flax 0.7.2、optax 0.1.7 與 torch 2.2.2+cu121 在 Python 3.8.20 共存；既有 12 項 S2 測試通過。必須釘 `nvidia-cuda-nvcc-cu12==12.1.105`（ptxas 須與系統 CUDA 12.1 nvlink 同版）。
- [x] P1 速度門檻（2026-12-07，GPU1，replay 10 萬列）：RLPD 134→11.1 ms/trigger（12.1×）；AWAC-r 15.9→2.5 ms/update（6.3×）。RLPD jit 本體 9.3 ms、host 抽樣 3.9 ms（部分重疊）。TF32 只快 22%，維持 fp32 highest；`--xla_gpu_deterministic_ops=true` 無額外成本；scan 展開無效益。
- [x] P2 Runtime backend 化（2026-12-07）：`gpu_manifest(backend)` 對 JAX 只查 jax.devices()；`seed_all` 改為 lazy CUDA seed；peak memory 由 agent 回報；runner 不再每次更新讀 loss（只在 logging 邊界讀一次）；`scripts/train.sh` 匯出 `XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_FLAGS=--xla_gpu_deterministic_ops=true`。S2 12 項、parallel 8 項（1 opt-in skip）測試通過。
- [x] P3 RLPD JAX（2026-12-07）：`agents/rlpd_jax.py`；與 torch reference 同權重／同 batch／同 noise：梯度相對誤差 ≤2e-7、metrics ≤3e-6；G20 後參數只有 0.16% 元素 >1e-5（Adam 首步 ≈lr·sign(g)，round-off 級梯度翻號），全部 <2×lr。learner 與真實 32-lane runner 暫停／續跑 bitwise 相同；JAX worker 不初始化 torch CUDA。
- [x] P4 AWAC-r JAX（2026-12-07）：`agents/awac_jax.py`；梯度（含 L2）相對誤差 ≤1e-6、metrics ≤2e-7；runner 暫停／續跑 bitwise 相同。
- [x] P5 整合與 short run（2026-12-07）：正式 lock 只新增 JAX 套件、正式環境同步；YAML 版本 `s3-parallel32-jax-v1`、contract 與 implementation 名稱更新（factory 會拒絕不符的名稱）。正式環境測試：S2 12、parallel 8、JAX 11 全過。20k short（W&B online、影片）late-run SPS：SPReD-E 550、AWAC-r 246（原 67，3.7×）、Q-filter 546、TD3 601、RLPD 81（原 8.7，9.3×）；counter 全符合排程。正式 25 runs 預估約 30 小時（原約 190 小時）。
- [x] P6 文件：current_issue.md、repro/README.md、deviations.md、fidelity-gaps.md（G08）、protocol.yaml（G08 detail）、s2-implementation.md、parallel32.md。
- [x] P7 清理：刪除失效的 `performance_check.py` 與只適用 serial S3 的 `s3.py`、`summarize.py`、`recover_s3.py`、`scripts/check_s3.sh`、`scripts/resume_s3_recovery.sh`（可用 `git show 30bed37:<path>` 取回）；刪除 `.cache/{triton,torchinductor}` 與暫存 `.envs/jax-probe`。被程式讀取的設定／證據檔與受保護文件全部保留。

## 決策紀錄

| 日期 | 決策 | 理由 |
|---|---|---|
| 2026-12-07 | 只把 RLPD 與 AWAC-r 換成 JAX，其他三個方法維持 torch | SPReD-E 需要保留作者原碼依據；這三個方法不是瓶頸 |
| 2026-12-07 | 在現有 repo 的新 branch 上改，不從原始 repo 重寫 | 保留 S1 決策與現有測試作為 oracle，見 §0 |
| 2026-12-07 | 資料路徑先用階段 A（CPU 抽樣、每個 trigger 搬一次） | 抽樣結果與 torch 版完全相同，可逐步比對 |
| 2026-12-07 | 參數用純 JAX pytree + optax，不用 Flax module | layout 與 torch reference 一一對應，可直接複製權重做 parity；checkpoint 只是 numpy leaves；少一層版本相依 |
| 2026-12-07 | matmul precision 固定為 fp32 highest，啟用 XLA deterministic ops | 與 torch reference 數值一致（torch 預設不用 TF32）；TF32 只快 22%；deterministic ops 無成本且可精確續跑 |
| 2026-12-07 | 每個 trigger 一次抽出 G 組 minibatch（NumPy randint 一次呼叫），打包成單一 float32 陣列搬上 GPU | 與逐 round 抽樣同分布；row 不再與舊 torch 版逐一相同，parity 改在「相同 batch + 相同 noise」層級比對 |
| 2026-12-07 | 非有限值檢查延到每個 logging 邊界（≤50 env steps）一次 host 讀取 | 每次更新都 sync 會抵消加速；仍在任何 eval/checkpoint 之前停止 |
| 2026-12-07 | 序列化仍用 torch.save（JAX worker 只 import CPU torch，不建立 torch CUDA context） | checkpoint 格式對三個 torch 方法不變，風險最低 |
| 2026-12-07 | parity 標準：梯度（Adam 一階動量）與 metrics 緊密比對；參數只要求「>1e-5 的元素比例極小且 <2×lr」 | Adam 首步把 round-off 級梯度放大成 ±lr，逐元素 atol 不是正確標準 |
| 2026-12-07 | runner 續跑測試的暫停點必須是連續執行也存在的 collector batch 邊界 | 中途 stop_after 會改變 32-lane 切分（部分 lane 用不同版本 policy）；SIGINT 暫停一定在 batch 結尾，不受影響 |
| 2026-12-07 | P7 直接刪除（不建 archive/），以 git 歷史保存 | 使用者授權刪除不需要的檔案；archive 內的檔案 import 會失效，git 歷史是更乾淨的保存方式 |
