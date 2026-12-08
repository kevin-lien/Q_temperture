# Roadmap fix300：五個方法的公平比較（FetchPush）

日期：2026-12-07。前一版：`roadmap_fix200.md`（paper loop，pilot `artifacts/fix200/pilot-paperloop-gpu1-01`）。
目標：用一套**事先寫死、有出處**的規則決定五個方法（SPReD-E、RLPD、Q-filter、TD3、AWAC-r）的設定，
跑 1 seed 檢查、再跑 5 seeds，最後在本地端畫出 Fig. 1 風格的圖和 Table 1 風格的表。

## 0. 結論先講

1. **SPReD 論文對 RLPD 寫了什麼**（`docs/spred2509.15981v2.txt`）只有：
   - 第 114–115 行：「RLPD … uses symmetric buffer sampling and ensemble critics with Layer normalisation」。
   - 第 386–388 行：「implemented with author-recommended hyperparameters and input normalisation for optimal performance」。
   - 第 1011 行：「RLPD (also 10 critics)」。
   - Fig. 4（第 1010–1016 行）：4M 步 RLPD ≈ 4.75 h，TD3 ≈ 2.5 h，SPReD ≈ 2.62 h。
   - 第 1053 行：每次評估 25 個 test episodes、不加探索噪音（所有方法共用）。
   - **沒寫**：每次更新做幾步（UTD）、網路深度、γ、lr、entropy backup、warmup、有沒有 HER。
2. **RLPD 論文／官方程式**（Ball et al. 2023, arXiv 2302.02948；github.com/ikostrikov/rlpd）：
   - 一般設定：128 online + 128 offline（50/50 symmetric）、γ 0.99、lr 3e-4、10 critics、取 2 個算 target min、
     LayerNorm、τ 0.005、初始 temperature 1.0、target entropy −|A|/2、`start_training 5000`、不做 pretraining、
     每個 env step 做 G = 20 次梯度更新。
   - 和 FetchPush 最像的是 **Adroit（binary sparse reward 操作任務）**，官方指令多了
     `--config.backup_entropy=False --config.hidden_dims="(256, 256, 256)"`（3 層、不做 entropy backup）。
   - RLPD 不是 goal-conditioned 方法，論文和程式都**沒有 HER**。
3. **我們現在（fix200 paper loop）的 RLPD 已經等於「作者建議的 Adroit 設定」**，只有兩項不同，而且都是必須做的判斷：
   - **更新次數**：官方是每個 env step 20 次；SPReD 的 Fig. 4 耗時排除了這個（會多出論文 66 倍的時間）。
     我們用「每個 episode 結束時 20 次」（與 Fig. 4 相符，1.32 倍）。
   - **HER**：我們給所有方法同一套 HER（共用 collector 加的），包括 RLPD。
4. 所以 fix300 **不再「調 RLPD 讓曲線像論文」**。fix200 S5 的 a1/a2/a3（γ 0.98、拿掉 random warmup、2 層）
   都是挑「哪個比較像論文曲線」，是往答案調參，不公平，全部不用。改成下面第 1 節的規則，設定在跑之前凍結，
   結果是什麼就報告什麼。
5. **預期**：RLPD 很可能仍比論文早起飛（pilot：0.28M 到 0.5，論文約 0.65M），最終值接近論文（0.94 vs 0.968）。
   最可能的原因是 HER（論文沒說 RLPD 有沒有 HER）。這列為已揭露的差異，不再用調參掩蓋。

## 1. 規則：每個設定從哪裡來

優先順序：

| 等級 | 來源 | 說明 |
| --- | --- | --- |
| L1 | SPReD 論文明寫 | 描述的是作者實際跑的東西，最優先 |
| L2 | 該方法自己的論文／官方程式 | 選最接近 FetchPush 的 domain（RLPD → Adroit） |
| L3 | 公平原則 F1–F6（下面） | L1、L2 都沒寫時才用 |

L1 和 L2 衝突時以 L1 為準（例：RLPD 的 G=20 每 step 與 Fig. 4 耗時衝突 → 用符合 Fig. 4 的排程）。

公平原則：

- **F1 任務協定完全一致**（五個方法共用同一份 config 區塊，不是各自設定）：
  - FetchPush-v2 sparse，1M env steps，horizon 50。
  - 同一份 100 條 demo（`Main/FetchPush-v2.pkl`，成功率 0.20）。
  - 同一套 HER：每條 transition 再存一份 final-goal relabel（`shared.replay.her`，由 collector 加，與方法無關）。
  - 同一套 input normalisation（論文式 (2)：clip ±200、Welford、ε 1e-6、clip ±5）。
  - replay 1M rows。
  - 評估：每 5000 步、25 episodes、無噪音、同一個 seed 的 eval bank 五個方法共用。
  - seeds 0–4。
- **F2 更新時機一致**：所有方法都在 episode 結束時更新，warmup 門檻相同（replay 超過 10240 rows，含 HER）。
  每次更新做幾步由各方法自己的來源決定。
- **F3 方法本身的超參數照各自來源**，不為了「看起來公平」改成一樣（不強迫 RLPD 用 2 critics、不強迫 TD3 用
  10 critics）。SPReD 論文本身也是這樣比的（「author-recommended hyperparameters」）。
- **F4 demo 用法**：
  - TD3 不用 demo（L1：「operates without demonstration utilisation」），normalizer 從 0 開始。
  - 其他四個方法用同一份 demo，normalizer 用 demo 初始化（L1，第 1044–1045 行）。
  - 都不做 offline pretraining（L1：AWAC-r「without pretraining」；L2：RLPD「without doing any pre-training」）。
- **F5 計算量對得上論文**：每個方法 4M 步的預估耗時要和 Fig. 4 相符（`repro/schedule_cost.py`）。
- **F6 事先登記**：設定在跑之前凍結（config sha256）。1 seed 那一輪只能用來抓 bug，不能用來挑超參數。
  如果真的發現 bug，修 bug、改 version、五個方法全部重跑。

## 2. 五個方法的設定與出處

### 2.1 RLPD

| 項目 | SPReD 論文 | RLPD 論文／官方（Adroit） | fix300 | 等級 |
| --- | --- | --- | --- | --- |
| critics | 10，ensemble | `num_qs=10` | 10 | L1 |
| LayerNorm | 有 | 有 | 有 | L1 |
| 取樣 | symmetric | 128 online + 128 demo | 128 + 128 | L1 + L2 |
| input normalisation | 有 | — | demo 初始化的 Welford | L1 |
| 網路 | — | Adroit `(256, 256, 256)` | 3×256 | L2 |
| entropy backup | — | Adroit `backup_entropy=False` | False | L2 |
| target min 的 subset | — | `num_min_qs=2` | 2 | L2 |
| γ | —（0.98 是 TD3 系列的設定） | 0.99 | 0.99 | L2 |
| lr（actor／critic／temperature） | — | 3e-4 | 3e-4 | L2 |
| 初始 temperature／target entropy | — | 1.0／−\|A\|/2 = −2 | 1.0／−2 | L2 |
| τ | — | 0.005 | 0.005 | L2 |
| random warmup | — | `start_training 5000` | 5000 步 | L2 |
| pretraining | — | 無 | 無 | L2 |
| 每次更新做幾步 | Fig. 4：約 TD3 的 1.9 倍時間 | G = 20，每個 env step | 20，每個 episode 結束時 | L1 優先於 L2 |
| actor／temperature 更新 | — | 每 G 次 critic 一次 | 每 20 次 critic 一次 | L2 |
| HER | 「sparse goal 任務用 HER」（通用敘述） | 無（非 goal-conditioned） | 有（F1 共用） | L3 |

已排除的選項：

- a1（γ 0.98）：0.98 只是 TD3 系列的值，RLPD 自己的是 0.99。
- a2（拿掉 random warmup）：RLPD 自己的是 5000。
- a3（2 層）：Adroit 用 3 層。
- b1（每 step 1 次）：與 Fig. 4 不符。
- RLPD 不給 HER：等於只對 RLPD 拿掉任務協定的一部分，不公平（違反 F1）。

可選的額外實驗（不是主結果，預設不做）：跑一個標明為「RLPD without HER」的 sensitivity run，用來解釋和論文曲線的差距。
需要加每個 run 的 HER 開關，等主結果出來後再決定要不要做。

### 2.2 其他四個方法（fix300 不改，只登記出處）

| 方法 | 主要設定 | 出處 |
| --- | --- | --- |
| TD3 | 2 critics、2×256、Adam 1e-3、γ 0.98、batch 1024、不用 demo、每 episode 2 次 critic／1 次 actor | L1（第 1027–1033 行）+ 作者程式 `Standard_test.py:175-178` |
| Q-filter | 同 TD3，加 128 demo、λ1 1e-3、λ2 1/128、q1 比較、BC 對 demo batch 平均 | L1（第 176–188 行），DDPG 或 TD3 底不明（G05），用論文背景節的 TD3 |
| SPReD-E | 10 critics、α 10、其他同 TD3 系列 | 作者程式 + L1 |
| AWAC-r | 4×256、Adam 3e-4、γ 0.99、batch 896 + 128 demo、β 0.3、每 episode 2 次更新、不 pretraining、持續 resample demo | L1（無 pretraining、resample）、L2（AWAC 官方）、F5（Fig. 4：每 episode 2 次相符） |

### 2.3 已知、接受並揭露的差異（不修）

- RLPD 有沒有 HER、UTD 是多少，論文沒寫（G04）。RLPD 起飛時間可能仍比論文早。
- Q-filter 的底層是 DDPG 或 TD3 不明（G05）。pilot 單 seed 的 1M 值 0.93，論文 0.79。
- AWAC-r 的 β、架構論文沒寫（G03）。
- 作者用 serial loop；正式跑我們也用 serial（num_envs 1），1 seed 檢查也用 serial，避免 32 envs 平行收集造成的差異。

## 3. Steps

### S0：寫下規則（本文件）
- 本文件第 0–2 節就是事先登記的協定。
- **完成條件**：規則和每個設定的出處都寫好，之後不再依成績改。

### S1：公平性稽核工具 `repro/audit_fairness.py`
- 把第 2 節的表寫成程式裡的固定值，逐項檢查 config。不符就 FAIL。
- 檢查 F1：任務協定是共用區塊、TD3 不用 demo、其他四個都用同一份 demo。
- 檢查 F5：列出每個方法 1M 步的更新次數和 Fig. 4 的耗時比。
- 輸出 `artifacts/fix300/fairness-audit.json`。
- **完成條件**：稽核 PASS。

### S2：fix300 config
- 用 `python -m repro.make_fix300_configs` 產生：
  - `configs/fetchpush-fair-serial.yaml`（version `fix300-serial-fair-v1`，正式用，num_envs 1）。
  - `configs/fetchpush-fair.yaml`（version `fix300-parallel32-fair-v1`，32 envs，只用於快速檢查）。
- 演算法設定和 fix200 paper loop 完全相同（S1 證明它已符合規則），只換 version，W&B 會分到新的 group。
- `configs/fix200-s5/` 不再使用（2026-12-08 已刪除，連同 fix200 paperloop 與 UTD20 config；可從 git 歷史取回）。
- **完成條件**：S1 稽核兩個 config 都 PASS。

### S3：本地作圖／報表工具 `repro/report_fix300.py`
- 輸入：一個或多個 run root（例如 seed 0 和 seeds 1–4 分在不同資料夾、不同 GPU）。
- 完整性檢查：每個方法的每個 seed 都要有 status completed、同一個 config sha、200 個 eval 點（5k…1M）。
  缺任何一點就停（`statistics.missing_seeds_or_points: fail_completeness_do_not_impute`），不補值。
- 統計（`statistics` 區塊）：每個 seed 先做 trailing 5-point 平均，再跨 seed 算 mean ± SD（ddof 1）。
  表格的 1M 值用**未平滑**的 1M 評估（`smooth_endpoint_table: false`），另列 95% t 信賴區間。
- 輸出到 `artifacts/fix300/report-<label>/`：
  - `fig1_fetchpush.png/.pdf/.svg`：論文 Fig. 1 風格，只有我們的曲線。
  - `fig1_vs_paper.png`：加上論文數位化曲線（虛線）。
  - `per_seed.png`：每個方法一格，畫出每個 seed 的原始曲線。
  - `curves_raw.csv`、`curves_mean_sd.csv`。
  - `table1.md/.csv/.tex`。
  - `summary.json`。
- 和論文的比較（A1–A3）只**報告**，不當作調參依據。
- 修正 fix200 的 pilot 規則太寬的問題：1 seed 只報告「RLPD 第一次到 0.5 的時間 vs 論文 0.45–0.85M 窗口」，不給 PASS。
- 可選 `--wandb`：在同一個 W&B project 建一個 `job_type=analysis` 的 run，上傳圖和表。
- **完成條件**：用假的 5 seeds 測過、用 pilot 資料跑過。

### S4：回歸測試
- `test_paperloop`、`test_s2`、`test_parallel`、`test_jax_learners`，加上新的 `test_fix300`（稽核與報表）。
- **完成條件**：全部 PASS。

### S5：凍結 serial config、跑工程驗收
1. `python -m repro.make_fix300_configs --freeze-serial`
2. `python -m repro.accept_fix200 --config configs/fetchpush-fair-serial.yaml --gpu 1`
   - 五個方法各跑 20k 步。
   - RLPD 和 AWAC-r 在 10k 暫停再恢復，checkpoint 要和不中斷的一致。
   - counters 要等於預期。
- 用這些 short runs 量 serial 的 SPS，估計 S6／S7 要跑多久。
- **完成條件**：`artifacts/fix200/acceptance-fix300-serial-fair-v1.json` PASS（正式 gate 會檢查這個檔）。

### S6（你跑）：全部方法、1 個 seed（seed 0）
- 正式 config、formal stage、只跑 seed 0，五個方法同時在 GPU1。
- 只用來確認沒有 bug（完成、沒有 NaN、counters 對、曲線合理）。**不**用來挑設定（F6）。
- seed 0 的結果之後直接算進 5 seeds，不浪費。
- 跑完後我用 `report_fix300.py --label seed0` 做 1 seed 報告。

### S7（你跑）：全部方法、5 個 seeds
- 補跑 seeds 1–4（20 個 run），分到 GPU0（seeds 1、2）和 GPU1（seeds 3、4）。
- 跑完用 `report_fix300.py` 合併三個 run root，產出最終的圖和表。
- 把結果和差異寫進 `repro/fidelity-gaps.md` 和最終報告。

## 4. 圖要怎麼匯出（5 seeds）

- **本地資料是唯一的正式來源**：每個 run 的 `metrics.jsonl` 都有每 5000 步的 `eval/success_rate`
  （本地 append，和 W&B 上的是同一筆數字）。
- 匯圖不用從 W&B 下載，直接跑 `python -m repro.report_fix300 --run-root … --run-root … --label final`。
  統計方法和論文一致（per-seed 5 點平滑 → mean ± SD），圖、表、CSV 都會出來。
- W&B 只用來看進度。如果想在 W&B 上看到「每個方法一條平均線 + 陰影」：
  - 打開 workspace，在 runs 表格上方按 **Group**，選 **method**（每個 run 的 config 都有 `method`）。
  - W&B 的平滑和陰影定義和論文不同，只能當參考，不能當正式圖。
- 想把正式圖也放到 W&B：加 `--wandb`，會多出一個名稱為 `report-<label>` 的 analysis run，裡面有圖和表。

## 5. 狀態（2026-12-07 更新）

| Step | 狀態 | 產出 |
| --- | --- | --- |
| S0 | 完成 | 本文件第 0–2 節 |
| S1 | 完成 | `repro/audit_fairness.py`：fix300 兩個 config 106 項全 PASS；fix200 S5 a1/a3 與 UTD20 per step 會被判 FAIL |
| S2 | 完成 | `repro/make_fix300_configs.py`、`configs/fetchpush-fair{,-serial}.yaml`（與 fix200 paper loop 只差 version） |
| S3 | 完成 | `repro/report_fix300.py`，用 fix200 pilot 資料檢查：`artifacts/fix300/report-check-pilot-fix200/` |
| S4 | 完成 | test_fix300 4、test_paperloop 6、test_s2 12、test_parallel 8（1 個 opt-in skip）、test_jax_learners 11，全 OK |
| S5 | 完成 | serial config 已凍結（sha256 `c4b39f59…`）；`artifacts/fix200/acceptance-fix300-serial-fair-v1.json` PASS（5 個 20k short run counters 正確；RLPD、AWAC-r 10k 暫停→恢復 checkpoint 完全一致）；formal gate 開啟。serial 5 個同時跑約 270 SPS／run |
| S6、S7 | 待做（你跑） | 指令見回報 |

S5 之後不能再改訓練程式（`repro/runtime.py` 的 implementation hash 涵蓋的檔案），否則 seed 0 與 seeds 1–4 的
implementation sha 不同，暫停的 run 也無法 resume。報表／稽核工具不在 hash 內，可以改。

## 6. 結果與整理（2026-12-08）

- S6＋S7 合併為一次跑完 5 seeds：GPU1 seeds 0–2（15 runs，22:18→02:04）、GPU0 seeds 3–4（10 runs，22:17→01:37），25 個 run 全部 completed、counters 正確、無 incident。
- 報告：`artifacts/fix300/report-final/`，圖表另複製到 `assets/fix300/`；精簡版見 [roadmap_fix300_human.md](roadmap_fix300_human.md)。
- 檔案整理：作者原檔移到 `third_party/spred_author/`（`SPReD.py` 因訓練會 import 留在根目錄）；計畫文件移到 `roadmap/`；configs 只留 `fetchpush.yaml`、`fetchpush-fair-serial.yaml`、`fetchpush-fair.yaml`。implementation hash 未變（`af47225f…`，與 25 個 run 記錄相同）。
