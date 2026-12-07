# FetchPush 重現：S0–S3

> **目前狀態（2026-12-07）**：RLPD 與 AWAC-r 的 learner 已改為 JAX（`agents/rlpd_jax.py`、`agents/awac_jax.py`），SPReD-E／TD3／Q-filter 仍為 PyTorch。實驗版本 `s3-parallel32-jax-v1`。演算法數值（G20、10 critics、LayerNorm、128:128、AWAC 896:128、beta、LR、gamma、tau、warmup、loss）完全不變。遷移過程、驗收數據與決策見 [`../jax_migration_plan.md`](../jax_migration_plan.md)；偏差分類見 [`deviations.md`](deviations.md) 末節。
>
> 驗證（正式環境、實體 GPU1）：
> ```bash
> set -a; source .env; set +a
> export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_deterministic_ops=true
> "$SPRED_ENV_PREFIX/bin/python" -m repro.test_s2                       # PyTorch 方法語義（12 項）
> "$SPRED_ENV_PREFIX/bin/python" -m unittest repro.test_parallel        # 32-lane collector（8 項）
> "$SPRED_ENV_PREFIX/bin/python" -m repro.test_jax_learners --out artifacts/jax/test-jax-learners.json
> "$SPRED_ENV_PREFIX/bin/python" -m repro.bench_learners --torch-reference   # learner 吞吐
> ```
> `test_jax_learners` 以舊 PyTorch learner（`agents/reference_torch/`）為 oracle：相同權重、batch 與隨機數下比對梯度與 metrics，並在真實 FetchPush 32-lane runner 上做暫停／續跑 bitwise 比對。訓練入口不變，仍是 `scripts/train.sh`（它會匯出上面兩個 XLA 變數）。

目前task YAML已按使用者要求改成`environment.num_envs: 32`及獨立版本`s3-parallel32-v1`；歷史S0–S3驗收仍屬原單環境設定。平行版操作、既有SPS與驗證範圍見[`parallel32.md`](parallel32.md)。此變更未執行GPU benchmark，請用新的run-root自行試跑，不用歷史serial S3 auditor驗收平行版。

S0環境、S1資料／設定、S2五方法與工程介面均已驗收。S3於2026-12-04完成：12項語義測試、五方法20k短跑、五方法10k＋10k精確恢復對照、五方法200k／seed1001 pilot與15個W&B讀回。使用`s3-main-reconstruction-v1`，算法參數保持S2原值，新增10秒終端heartbeat與分段診斷影片；歷史S0–S2快照保留。詳[`S3報告`](../artifacts/s3/report.md)、[`S3 manifest`](s3-manifest.json)、[W&B彙整](https://wandb.ai/kevinboyulien-national-taiwan-university/spred-fetchpush/runs/wfm3zcov)。這是工程PASS，尚未完成正式25 runs或Table1性能重現。

## 已選定的環境

- uv 0.13.6、獨立 CPython 3.8.20，位置由 `.env` 的 `SPRED_ENV_PREFIX` 指定。
- 保留作者 pin：MuJoCo 2.3.7、Gym 0.26.2、Gymnasium 0.29.1、Gymnasium Robotics 1.2.4、Cython 0.29.21。
- torch 2.2.2+cu121、NumPy 1.24.4；其餘版本、來源及 SHA-256 以 `requirements.lock.txt` 為準。
- CUDA 只暴露實體 GPU 1（UUID），PyTorch 程序內為 `cuda:0`；EGL 另以 `MUJOCO_EGL_DEVICE_ID=1` 選卡。更換卡時必須驗證 EGL PCI 與 CUDA UUID 對應。
- 只排除原 requirements 中未使用的 TensorFlow，保留原檔；理由與解析證據見 `deviations.md` 及 `artifacts/s0/author-dependency-resolution.log`。

## 從乾淨 checkout 建立環境

需要 Linux x86_64、NVIDIA driver／EGL、uv、ffprobe。此 lock 針對這個平台，並非跨平台 lock。若沒有本機 `.env`，先複製 `.env.example` 並填入 repo 路徑及 GPU UUID；既有 `.env` 不覆寫。

```bash
bash scripts/setup_s0.sh
```

`setup_s0.sh` 自動讀取 `.env`，以固定版本與 hashes 同步獨立環境，不更動 base／rpd／rpd_octo，也不新增全域 Python executable。它只套用已凍結 lock，不重新選版本；CUDA 套件可由 NVIDIA 官方鏡像下載，仍須符合原 lock hash。Gym 與 setproctitle 在本機由鎖定 sdist 建 wheel，需要可用的系統 C 編譯工具；runtime packages 已鎖定，但不宣稱在不同編譯器上得到位元相同的 wheel。

## 重跑環境驗收

```bash
# CUDA、兩個 50-step episodes、成功不終止、EGL 及 MP4。
bash scripts/check_s0.sh

# 加上既有 W&B 認證／online 寫入／遠端讀回驗證與影片上傳。
bash scripts/check_s0.sh --wandb-online
```

第一個命令會標示 `ENV_PASS_WANDB_PENDING`，只有包含 W&B 驗證的完整檢查才標示總體 `PASS`。每次 `--wandb-online` 會建立一個 `job_type=environment-check`、`stage=s0` 的診斷 run；不屬正式 25 個 training runs，也不記錄論文 success 曲線。已登入的 W&B 認證由 SDK 沿用，不把 key 複製到 `.env` 或報告。

輸出預設為 `artifacts/s0/env-smoke.json`、`random-policy.mp4`、`random-policy.png`。JSON 記錄 CUDA optimizer smoke、實體 GPU UUID、EGL persistent UUID／可取得的 PCI identity、reward／success／horizon、影片 ffprobe 驗證及 W&B 連結。每次預設完整檢查有101次環境診斷互動（兩集共100次加一個成功語義檢查），**RL training interactions=0**；本次兩次嘗試共202次診斷，均保留於`incidents.json`。W&B上傳完成後，遠端summary／history索引可能稍晚可見，因此檢查會在最長60秒內重試讀回，並驗證遠端影片存在。

## 來源與結果檔案

- `repro/env-manifest.json`：這次 S0 的環境與來源鎖定結果，包含所有驗收狀態及 W&B 連結。
- `artifacts/s0/report.md`：驗收摘要與限制。
- `artifacts/s0/source-before.json`、`tracked-before.patch`：執行前 Git／原始檔指紋。
- `artifacts/s0/existing-environments-before.json`：舊 Conda 環境 metadata 指紋，用於執行後比對。
- `artifacts/s0/sources.json`、`sources/`：已核對 hash 的正式論文與 supplementary ZIP。
- `artifacts/s0/supplement-vs-main.patch`：來源版本差異；S0 不決定哪個入口產生 Table 1。
- `artifacts/s0/method-availability.json`：只有 SPReD-E 有本地原碼；其餘四個目標方法待 S2。
- `artifacts/s0/installed-packages.txt`、`compile.log`、`install.log`、`pip-check.log`：安裝與相容性證據。

重選依賴是環境變更，先更新 constraints／deviations，再產生新的 lock 並重新做完整 smoke；不能在正式比較期間無紀錄升版：

```bash
set -a
source .env
set +a
uv pip compile --python "$SPRED_ENV_PREFIX/bin/python" \
  repro/requirements-reproduction.in -c repro/requirements-constraints.txt \
  --torch-backend cu121 --generate-hashes --emit-index-url --emit-index-annotation \
  -o repro/requirements.lock.txt
```

## S1：單一設定與驗收

後續只從`configs/fetchpush.yaml`修改任務／steps／seeds／evaluation／各方法超參數，機器路徑與GPU仍由`.env`提供。這是**未正式凍結的完整候選**；S2已實作候選baseline，但其原比較配置未知仍須揭露。`protocol.yaml`引用YAML字段以記錄來源與衝突，不是第二套訓練設定；resolved-method snapshots放在artifacts作稽核，不供手動修改。

```bash
# 重驗固定資料與候選設定；已有eval bank時不重跑6250個診斷步。
bash scripts/check_s1.sh

# 需要重新驗證125個reset與step RNG時才重建bank；仍不訓練agent。
bash scripts/check_s1.sh --refresh-eval-bank
```

S1檢查使用本工作區已封存的來源／S0指紋；若移至乾淨checkout，需要按`source-manifest.json`與`artifacts/s0/sources.json`重新取得相同來源及建立來源snapshot，不能只複製空的artifacts目錄。最後從乾淨checkout訓練／重現的完整流程將於S2–S5實作及驗證。

核心交付：`configs/fetchpush.yaml`、`protocol.yaml`、`data-manifest.json`、`eval-bank.json`、`source-manifest.json`、`sources.md`、`fidelity-gaps.md`、`artifacts/s1/settings-comparison.md`及`protocol-audit.json`。所有影響訓練的字段都有明確值與來源／假設，TD3的唯一null表示刻意沒有demo路徑；其resolved config不含demo或其normalizer統計，S2已測試實際loader不開demo檔。

可選將驗收與設定artifact發佈至已登入的W&B（本次執行已完成一次；重跑會新增protocol-audit run）：

```bash
set -a
source .env
set +a
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks protocol \
  --config configs/fetchpush.yaml --protocol repro/protocol.yaml \
  --out "$SPRED_OUTPUT_ROOT/s1/protocol-audit.json" --wandb-online
```

`PASS_WITH_DISCLOSED_ASSUMPTIONS`表示S1資料／配置／證據完整可供S2，不表示baseline作者配置已全部查明或Table1性能已重現。查看`fidelity-gaps.md`的8類限制；S2實作及S3短跑／pilot後才可正式凍結。

## S2：執行與驗收

不需手動activate；下列入口自動載入`.env`，只暴露實體GPU1，方法／seeds循序執行。每次啟動核對Python與核心套件版本，W&B必須online，沿用已有login。預設torch只用1個CPU thread以避免小網路占用所有實驗室CPU；可在`.env`設`SPRED_TORCH_THREADS`，值會存進manifest並參與恢復核對。

```bash
# 只展開設定與manifest，不建立W&B run、不做環境互動。
bash scripts/train.sh --config configs/fetchpush.yaml --stage interface --method all --validate-only

# S2完整驗收：11組語義測試、五方法各1000步、500+500恢復比對、W&B遠端讀回。
# 已完成且code/config hash一致的interface run會略過；有失敗或不同code hash的目錄須保留並另選root。
bash scripts/check_s2.sh --interface-root artifacts/s2/accepted-interface --resume-root artifacts/s2/accepted-resume

# 單一方法、stage內指定seed；超參數仍只改YAML。
bash scripts/train.sh --config configs/fetchpush.yaml --stage interface --method sprede --seed 1000 --video \
  --run-root artifacts/s2/accepted-interface

# 可指定子集合；--manifest可驗證後使用先前展開的同一launch manifest。
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method sprede,qfilter --validate-only
```

S3使用同一入口；各方法的短跑與pilot分開執行：

```bash
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method all
bash scripts/train.sh --config configs/fetchpush.yaml --stage pilot --method all
```

正式命令`--stage formal --method all`仍有閘門：需要`frozen_for_formal`狀態與同config hash的`artifacts/s3/acceptance.json`，目前會拒絕開始。`--validate-only`可安全預覽25個run。

五方法實作：`agents/deterministic.py`包含作者網路SPReD-E、官方更新移植TD3及依paper重建的point Q-filter（PyTorch）；`agents/awac_jax.py`為RLKit weighted logprob更新、持續重抽固定demo、不pretrain；`agents/rlpd_jax.py`依官方JAX learner實作10 critics／LayerNorm／50:50／20:1（兩者皆JAX）。原PyTorch版保留於`agents/reference_torch/`僅供測試比對。來源分類及修改邊界見[`s2-implementation.md`](s2-implementation.md)。

數值超參數（LR／batch／gamma／tau／warmup／G等）讀唯一task YAML；`runtime-contract.json`只列**已實作的語義與字段名稱**，不是第二套超參數。拼錯字段、未知activation/loss/normalization等會明確報錯，避免改了YAML卻沒生效。若要改算法語義，須實作、驗證並建立新實驗版本。

每run目錄包含`task-config.yaml`原檔、`resolved-config.json`、`run.json`（來源／依賴／code hash、GPU、W&B id）、`metrics.jsonl`、`evaluation.jsonl`、`events.jsonl`、`progress.json`及`checkpoints/{latest|final}.pt`。影片可用`--video`，本次錄final eval第一集且含失敗，不增加train steps；S5的3集代表影片另按計畫產生。

W&B每method／seed獨立run，`method`、`training_seed`、`stage`可篩選，`group=experiment_version/stage`。`eval/success_rate`綁定`train_env_steps`，training／evaluation步數、各optimizer counter、loss／grad／Q分布、BC／weight等另外記錄。W&B artifact包含config、eval records及checkpoint檔名／SHA256／本機位置；**完整replay checkpoint保存在本機，沒有假稱已全部上傳雲端**。W&B未能online初始化時會停止並回報，不自動offline。

## Checkpoint與恢復界線

checkpoint atomic replace，包含online／target模型、所有optimizer、normalizer count／mean／M2、replay內容／ring指標、Python／NumPy／torch CPU／CUDA RNG、MuJoCo physics／env／action RNG、counter及W&B id。保留一個latest，完成時保留final；只在完整episode及其更新／eval後保存。

可用Ctrl+C或SIGTERM請求在**目前episode結束後**保存並暫停，launcher會等待子程序完成。resume須同code、config、核心runtime、GPU及CPU thread設定，且從原run目錄的乾淨暫停點恢復。例：

```bash
# 受控暫停只供interface驗收；完整budget仍是YAML的1000。
bash scripts/train.sh --config configs/fetchpush.yaml --stage interface --method awac_r \
  --run-root artifacts/s2/my-resume-check --stop-after-env-steps 500
bash scripts/train.sh --config configs/fetchpush.yaml --stage interface --method awac_r \
  --run-root artifacts/s2/my-resume-check \
  --resume artifacts/s2/my-resume-check/awac_r-seed1000/checkpoints/latest.pt
```

SIGKILL／斷電／crash可能遺失checkpoint後的真實互動，無法證明精確1M。此時不會靜默rollback並重複計數；保留failed／interrupted attempt與事件，另開有紀錄的新attempt。硬體／kernel／driver變動也不宣稱bitwise continuation。本次同機連續1000與500+500，以及五方法有optimizer動量後的下一次更新，已做精確狀態比對。

S2工程PASS代表可進S3；1k介面曲線與影片不能代替五seed的正式learning curves。S3仍需檢查實際warmup之後的長段訓練與成本，尤其RLPD的G20不能從前1000步吞吐推估。


## S3：10秒進度、短跑與pilot

> 2026-12-07：單環境 S3 專用的驗收／恢復工具（`s3.py`、`summarize.py`、`recover_s3.py`、`scripts/check_s3.sh`、`scripts/resume_s3_recovery.sh`）與已失效的 `performance_check.py` 已從工作樹移除；它們只適用歷史 serial S3（`s3.py` 本身拒絕平行版設定）。需要重看時以 `git show 30bed37:<path>` 取回。下文提到 `check_s3.sh` 的段落僅為歷史紀錄；目前執行訓練請用 `scripts/train.sh`。

`recording.terminal_interval_seconds: 10`是目前的唯一進度間隔設定。訓練開始後，獨立timer每10秒在stdout直接印出並flush：

```text
[short / sprede / seed=1000] step=15,800/20,000 SPS=258.61 steps/s avg_SPS=316.00 phase=update critic=426 actor=213 loss=0.14151 eval=0.080
```

`SPS`是最近視窗的**真實training environment interactions / 實際秒數**；`avg_SPS`是累積值。時間含更新、eval、checkpoint；eval本身的步數不加到train step，因此長eval期間SPS可為0，phase會顯示原因。timer不等episode結束才印，也不動training RNG／W&B。raw heartbeat在各run的`terminal-progress.jsonl`；主要metric／eval與W&B另存。初始及結束也會輸出一次。

S3完整流程（只在確定要跑整個階段時執行）：

```bash
bash scripts/check_s3.sh run --config configs/fetchpush.yaml
```

依序執行五方法各20k／seed1000、五方法各10k暫停＋10k恢復並對照主短跑結果、五方法各200k／獨立seed1001 pilot。原計畫驗收軌跡合計1.2M training steps及300k eval steps；若有未保存的中斷分支，額外物理互動必須另外計帳。短跑工程通過後才開始pilot，不以短跑分數挑設定。固定short 10k／20k及pilot 50k／100k／200k錄原eval第一集，不額外加training steps；影片與W&B即時上傳。

從自己的tmux終端**再跑一輪20k試跑**，要選新的output root，避免完成紀錄被略過：

```bash
cd /home/kevinlien/Q_temperture
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method all \
  --run-root artifacts/s3/tmux-recheck-01 --video
```

只試一個方法就將`--method all`改為`--method sprede`（或awac_r、qfilter、td3、rlpd）。下一輪另用`tmux-recheck-02`等新目錄；已完成且hash相同的run會SKIP，不會覆寫。這些仍是非正式seed1000重查，不可併成獨立training seeds。腳本會自行載入`.env`，不需手動activate，tmux中可直接看每10秒的step／SPS。

只重新驗收或整理已完成資料：

```bash
bash scripts/check_s3.sh audit-short --config configs/fetchpush.yaml
bash scripts/check_s3.sh report --config configs/fetchpush.yaml
```

`report`檢查15個run／W&B、1M容量replay儲存、產生raw及trailing5 pilot圖、後段吞吐與25-run預算。這是單seed診斷圖，不含跨seed SD，不能代替S5五seed圖。輸出`artifacts/s3/{report.md,acceptance.json,pilot-curves.json,budget.json,storage-probe.json,figures/}`及`repro/s3-manifest.json`。正式25 runs仍需後續指定與凍結，這個流程不會啟動S4。

S3之後code hash只綁定實際training runtime及其依賴／CLI，包含progress、replay、agent與checkpoint；audit／plot／test工具另在`artifacts/s3/audit-source-snapshot/`封存hash與原檔。這避免單純修正報告欄位使同算法的精確checkpoint失效，不放寬training code或config核對。

本次RLPD pilot約145.1k時遭遇非正常程序中斷（exit143，來源未確認）；原attempt與W&B保留。從140k完整checkpoint建立明確標記的非正式fork，繼承模型／optimizer／normalizer／replay／RNG／環境與歷史，再接60k；不宣稱原attempt乾淨暫停。額外未保留training互動5128–5150步及eval1250步寫入`artifacts/s3/recovery-lineage.json`與最終報告。恢復分支的prefix另標`recovery/inherited_prefix=1`。此處理僅供本次非正式S3，不可用於掩蓋S4精確1M的額外互動；`recover_s3.py`是本次事件專用工具，不是一般resume入口。
