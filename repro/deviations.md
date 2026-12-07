# S0 環境選擇與偏差

本檔記錄環境選擇，不表示已完成 S1 訓練協議。未修改原始 `requirements.txt`、`SPReD.py` 或兩個訓練入口，S0／S1未啟動RL訓練；S2僅做必要更新測試與1k介面驗收，另列如下。

| 類別 | 選擇／證據 | 對忠實性的解讀 |
| --- | --- | --- |
| 環境工具 | uv 0.13.6、專案獨立 CPython 3.8.20；作者 README 是 Conda／Python 3.8 | 工具不同，Python minor 維持作者基準；既有 Conda 環境保留 |
| 作者明確依賴 | mujoco 2.3.7、gym 0.26.2、gymnasium 0.29.1、gymnasium-robotics 1.2.4、Cython 0.29.21 | 五個原始精確 pin 全保留 |
| 未鎖定套件 | torch 2.2.2+cu121、NumPy 1.24.4、pandas 2.0.3、matplotlib 3.7.5 | 重現者選擇，不宣稱作者實際使用版本；完整 transitive hash lock 另存 |
| TensorFlow 排除 | 原始三個 Python 檔案的 AST import audit 均未見 TensorFlow。測試的 TensorFlow 2.13.1／torch 2.2.2+cu121 組合，typing-extensions `<4.6` 與 `>=4.8` 無交集；解析 log 已保留 | 只排除 FetchPush 路徑未使用套件。不宣稱所有舊 TensorFlow／torch 組合均無解；不改動算法 |
| 工程依賴 | 加入 W&B 0.19.11、PyYAML 6.0.2、imageio 2.35.1、imageio-ffmpeg 0.5.1 | 為 Python 3.8 的記錄、設定與 MP4 工具；完整版本以 lock／manifest 為準 |
| 套件鏡像 | PyPI CUDA 套件下載偏慢，改加 NVIDIA 官方 https://pypi.nvidia.com；torch 仍用官方 cu121 backend；強制驗證原 lock 的 hashes | 只改下載來源，不改套件版本或驗證標準；保留中止的 PyPI 安裝 log |
| NCCL 來源例外 | NVIDIA 鏡像的 NCCL 2.19.3 wheel hash 為 `802756f0...`，不符原 PyPI wheel `a9734707...`，已拒絕安裝；constraints 明確指定原 PyPI wheel URL，lock 保留原 SHA-256 | 沒有將鏡像的新 hash 加入允許清單，也沒有放寬驗證；版本與原選定的 wheel 均不變。`nccl-pypi-source.json` 與 `install-mirror-hash-rejection.log` 保存證據 |
| GPU | 實體 NVIDIA GPU 1 以 UUID 設定 CUDA_VISIBLE_DEVICES，程序內為 cuda:0；EGL 另設 MUJOCO_EGL_DEVICE_ID=1 | 使用者指定，只用這張卡；檢查 CUDA process UUID 與可取得的 EGL PCI identity |
| Headless | MUJOCO_GL=egl；無 DISPLAY 依賴；影片由另一個 smoke env 產生 | 僅環境驗收，不產生正式 evaluation 或 training 結果 |

`artifacts/s0/import-audit.json`、`author-dependency-resolution.log` 與 `env-smoke.json` 保存檢查證據。PyTorch CUDA runtime 12.1 是 wheel 隨附 runtime，不能用 NVIDIA driver 的版本號代替。

S1 仍須決定 paper／main／supplement 的 tau、lambda1、HER reward、bootstrap 與 baseline 設定；S0 未做任何這類算法選擇或修補。

## S1 已選定的候選協議（未實作訓練）

目前唯一設定是`configs/fetchpush.yaml`，來源與理由是`protocol.yaml`；不是正式凍結版本。S1沒有修改原agent／入口，沒有執行RL更新。

- **來源衝突選擇**：SPReD-E採main的tau0.005、lambda1=0.001、terminated-only bootstrap、含HER rows的warmup及episode-end更新；保留main的current achieved goal HER reward，明列與環境語義差異。不能聲稱已知道Table1使用哪版入口。
- **算法重建**：Q-filter用TD3 twin／Q1點估計、strict greater-than及SPReD §3的full-demo expectation／action sum；原比較實作缺失，與現有EnsQfilter accepted-only mean不等價。此差異不是數值修補。
- **原法移植候選**：AWAC-r以原文TableII與manipulation beta、官方Gaussian weighted logprob update，取消pretrain並持續重抽demos。RLPD保留原法ensemble／LayerNorm／50:50／G:1更新，採Adroit式三層及無entropy backup的稀疏robotics轉用假設。兩者的SPReD FetchPush特定配置仍未知。
- **數值防護計畫**：SPReD-E的beta零值及overflow處理、Q-filter空mask、AWAC stable softmax、RLPD stable tanh logprob均已明列；S2尚須實作與驗證正常區間梯度。不得因S1通過就稱作者算法已修好或已通過訓練。
- **工程**：新增單一YAML loader、duplicate-key／scope／TD3 data-isolation等檢查、資料manifest、eval reset bank與來源對照；不加入新temperature方法、teacher或其他任務。RLPD自帶temperature optimizer是原法元件。
- **統計**：主報ddof1另附ddof0、trailing五點及0.05描述性尺度均預先指定。整數success grid支持作者可能用ddof0只是條件推算，不把它當成已確認作者口徑或改選較接近者。

完整8類忠實性缺口見`fidelity-gaps.md`；可進S2實作，不可直接開始正式25 runs。


## S2 實作後分類

- **作者可追溯路徑**：原`SPReD.py`／`Standard_test.py`保持位元相同；新adapter重用原Actor與VectorisedCritic。正常正beta區間，兩critic／一actor更新與作者實測參數最大差異0，RNG消耗相同。
- **數值防護**：SPReD-E只在未飽和ramp算exp，正beta保留forward／gradient；零beta採預定正advantage→1、其餘0的分支。它不是原碼在0/0下的結果，仍是明列防護。Q-filter空mask給0但保留full-demo分母／action sum；不把EnsQfilter改名。AWAC用stable softmax且detach，RLPD用stable tanh Jacobian。非有限loss／gradient直接記事件並停止，不nan_to_num或加gradient clipping。
- **算法重建／移植**：TD3 twin Q1、Q-filter點估計、AWAC-r Gaussian weighted logprob、RLPD ensemble／LN／50:50／G20分開實作；不強迫相同critic數或UTD。S1未知的SPReD baseline原設定仍未知，性能接近也不會解決身分問題。
- **保留的paper/code差異**：main tau、lambda1、low UTD、current-goal HER reward與terminated-only bootstrap均未暗改；測試可以偵測current／next reward不同，但不以測試為理由切換算法。
- **工程**：新增單一Bash／YAML入口、ring replay（與作者logical sample／eviction比對）、float64 Welford、online-only W&B、自訂env-step橫軸、JSONL、atomic full checkpoint及同run恢復。eval隔離training RNG／normalizer；TD3不碰demo。kernel／driver／runtime更動不宣稱bitwise可續跑。
- **恢復限制**：精確resume只接受同code／config／runtime、明確保存的完整episode暫停點。SIGINT／SIGTERM先完成episode；crash／SIGKILL可能有未保存的真實互動，保留failed attempt並另記重跑，不讓1M計數抹去物理互動。

詳見`s2-implementation.md`、`artifacts/s2/semantic-tests.json`及`acceptance.json`。完整replay checkpoint保留本機，W&B上傳的是config／evaluation／checkpoint index與SHA256，不冒稱已雲端保存所有replay。

## S3工程與事件（2026-12-04完成）

- **工程記錄**：新增10秒獨立stdout timer、每次50步episode的計時與counter、固定eval時點的診斷影片、15-run驗收與單seedraw／trailing5圖。12項測試通過；五方法20k與10k＋10k的完整訓練狀態精確相同。
- **未採用的效能試驗**：搬移／diagnostic／foreach Polyak／compile只用synthetic replay評估；所有候選未採用，實際runtime hash保持`dc1a4fdf38dacd5a7beda1d62a0d91cc6d3b6f81505f4008578006e6992c67db`，未減RLPD的G20。audit／plot工具另存來源快照，不與訓練runtime混算。
- **未解的性能診斷**：SPReD-E低weights與AWAC-r估值偏移皆保存證據；未以Q clipping、改policy、改UTD、改資料或調參修飾曲線。
- **中斷與非正式fork**：RLPD pilot約145.1k遭非正常程序中斷，監督命令exit143、來源未確認。原attempt完整封存，從140k完整checkpoint接60k的新W&B分支標記繼承prefix；關鍵checkpoint狀態完全複製，僅改tracking id及lineage。額外實際互動另計，沒有宣稱原run乾淨暫停或只有200k物理互動。詳`artifacts/s3/recovery-lineage.json`與S3報告。恢復後放於獨立tmux，不操作實驗室既有sessions。
- **忠實性與正式範圍**：算法／資料／環境／eval候選參數維持S2；S3完成不代表G01–G08解除，未開始S4，未把pilot seed1001列入正式0–4。

## 使用者要求的平行採樣候選（2026-12-04）

另建`s3-parallel32-v1`，由`environment.num_envs`控制CPU subprocess數量，預設32。保留各方法原agent／loss／batch及全域optimizer更新預算，GPU批次選動作。此改動會改變lane seeds、policy批次使用時點、HER完成／插入時機、normalizer與replay資料順序；不能宣稱bitwise或完整作者串行協議等價。短跑結束時保留未完成軌跡而不偽造HER。詳細checkpoint邊界、保存基準、CPU檢查與GPU尚未執行範圍見`parallel32.md`。既有S3驗收與原程式snapshot不覆寫，formal仍封鎖；GPU實測由使用者執行。

## RLPD／AWAC-r 改用 JAX learner（2026-12-07）

背景：PyTorch eager 版 RLPD 每次互動的 G20 更新約 130 ms（約 8 SPS），profiler 顯示 GPU 利用率約 11%，瓶頸是逐個 kernel 的 dispatch／launch；AWAC-r 每次更新約 13–16 ms。完整紀錄見 `../jax_migration_plan.md`。

| 類別 | 內容 | 對忠實性的解讀 |
| --- | --- | --- |
| 依賴 | 新增 jax／jaxlib 0.4.13（cuda12.cudnn89）、optax 0.1.7 與其相依套件；`nvidia-cuda-nvcc-cu12==12.1.105`（ptxas 必須與系統 CUDA 12.1 nvlink 同版）。既有套件版本一個都沒變 | Python 3.8 可用的最後一版 JAX；只影響 RLPD／AWAC-r 的 learner |
| 執行環境 | `scripts/train.sh` 匯出 `XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_FLAGS=--xla_gpu_deterministic_ops=true`；matmul 精度固定 fp32（不用 TF32） | 與 PyTorch 預設精度一致；deterministic ops 讓精確續跑可行，實測無速度成本 |
| 工程：抽樣 | 每個 trigger 一次 `randint` 抽出 G 組 minibatch，在 CPU 正規化後打包成單一 float32 陣列搬上 GPU | 與逐 round 抽樣同分布（有放回、demo 先的交錯、AWAC 的 online+demo 串接都不變），但 row 序列與舊 PyTorch 版不同 |
| 工程：數值檢查 | 非有限 loss／gradient 在 GPU 上累積旗標，於每個 logging 邊界（≤50 env steps）與每次 checkpoint 前讀回一次 | 仍在任何 eval／checkpoint 之前停止，不 nan_to_num、不 clipping |
| 工程：隨機數 | JAX PRNG key 由已 seed 的 NumPy 亂數流抽一個整數初始化，並存入 checkpoint | 新版本的確定性亂數流；不與舊 PyTorch 版或官方 RLPD bitwise 相同 |
| 驗證 | `repro/test_jax_learners.py`：相同權重／batch／noise 下，梯度相對誤差 ≤1e-6、metrics ≤3e-6；G20 後 >1e-5 的參數元素 ≤0.16%，全部 <2×lr（Adam 首步把 round-off 級梯度的正負號放大）；learner 與真實 32-lane runner 暫停／續跑 bitwise 相同 | 演算法語義與已驗收的 PyTorch 版相同 |

舊版 `s3-parallel32-v1`（PyTorch RLPD／AWAC-r）的結果與新版本 `s3-parallel32-jax-v1` 不可混在同一張圖或表中。
