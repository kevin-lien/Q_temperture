# Agent 工作規則（Claude、Codex 和其他 coding agent 共用）

這份檔案寫的是：在這個 repo 做實驗時，agent（和人）要照什麼流程做、檔案放哪裡、成果用什麼格式交出來。
`CLAUDE.md` 的 GPU 規則照樣有效。兩份檔案如果有衝突，以 `CLAUDE.md` 和使用者在對話中的指示為準。

## 1. 資源規則（RLLab 伺服器是共用的）

- **GPU：只用 GPU 1**（`GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`）。GPU 0（`GPU-e210c744-ce0f-b76f-fb00-ef838c014d81`）是學長的，**絕對不用**，也**不同時用兩張**。GPU 1 可以全部用（同時最多 3 個 ManiSkill run，約 11 GB）。
- **GPU 工作要使用者在對話中明確要求才啟動**；沒有要求時，寫好程式、給使用者確切的指令，由使用者自己跑。
- **CPU：我們的程式加起來不超過 55%**。長時間的 run 用 `taskset -c 0-9`（20 核裡的 10 核，最多 50%）。
- 只在 CPU 上做的檢查要把 GPU 藏起來：`CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`。
- 長時間的 run 一律用 detached 的方式跑（`setsid nohup ... &`），關掉 SSH 也會繼續。
- 開 GPU 0 監看程式時，**只能停自己 uid 的程式**，別人的程式絕對不碰。
- 只停自己啟動的程式，而且用 PID 停（`pgrep -f` 可能會配到自己的 shell）。
- 監看要省：用一次性的背景等待（等到某個狀態檔出現某一行），不要每幾分鐘回報一次。

## 2. 資料夾的意義

| 路徑 | 放什麼 | 進 git？ |
|---|---|---|
| `results/` | **所有實驗成果的正式位置**（進 git）：`results/README.md`（總表）＋ `results/expN/`（每個實驗一個資料夾） | ✅ |
| `results/README.md` | 總表：每個實驗一節，寫問題、設定、主要結果、代表圖、狀態、連結 | ✅ |
| `results/expN/` | 一個實驗的成果：`summary.md`、`fig_*.png`、自動產生的表（`results.md`、`*.csv`、`*.json`）；有子實驗時再分子資料夾（例如 `results/exp4/stackcube_c5/`） | ✅ |
| `runs/` | **原始 run 資料**（不進 git）：`metrics.jsonl`、`run.json`、checkpoint、log、W&B。一個實驗一個子資料夾（`runs/expN-<短名>/`）。`runs/tmp2` 連到 `/tmp2/<user>/Q_temperture/artifacts`（大型 ManiSkill run 放 `/tmp2`，因為 `/` 快滿了） | ❌ |
| `roadmap/` | 實驗**計畫**和工作紀錄（開跑前寫好的假設、組別、判讀標準、步驟） | ✅ |
| `experiments/` | 實驗程式：訓練 worker、launcher、畫圖腳本、測試（`test_*.py`） | ✅ |
| `scripts/` | shell 包裝腳本（會檢查只用 GPU 1）、環境設定、排程 | ✅ |
| `configs/` | YAML 設定檔（`configs/expN/` 放某個實驗專用的） | ✅ |
| `teachers/` | 凍結的老師 checkpoint（`.pt`／`.npz`，`.pt` 旁邊放同名 `.json` 記錄驗證成功率） | ✅ |
| `repro/` | FetchPush 重現用的 runtime、agent、測試、評估種子庫 | ✅ |
| `docs/` | 論文 PDF、數位化的論文圖表 | ✅ |
| `Demonstrations/` | 作者提供的 demo 資料 | ✅ |
| `third_party/` | 作者原始程式（不改、不執行） | ✅ |
| `visualizations/` | 影片、軌跡圖 | ✅ |
| `artifacts` | 舊名字，連到 `runs/`（讓舊的設定檔和腳本還能用）；新的程式寫 `runs/` | ❌ |
| `.env`、`my_commands.txt`、`send_package/` | 個人設定和個人檔案 | ❌ 不要 commit |

## 3. 做一個新實驗的流程

1. **編號**：看 `results/README.md` 最後一個編號，新的實驗用下一個（例如 `exp5`）。同一個問題的延伸（換任務、加組別）放在同一個 `expN` 裡當子實驗，不另開編號。
2. **計畫（開跑前）**：在 `roadmap/expN_<短名>.md` 寫：
   - 問題／假設
   - 設定表（環境、老師、步數、seeds、學習器、評估）
   - 組別表（實驗組、對照組）
   - **判讀標準**（事先定好，跑完不改）
   - 步驟表（每一步做什麼、過關條件）
   - 預計時間
3. **程式**：放在 `experiments/`；新的功能要加測試，在 CPU 上（GPU 藏起來）跑過。
4. **Smoke**：短跑（例如 10 萬步）＋自動檢查（run 完成、有評估、沒有 NaN、老師比例合理）。過了才跑正式。
5. **正式**：detached、只用 GPU 1、CPU 綁核，原始資料寫到 `runs/expN-<短名>/`（大的寫到 `runs/tmp2/`）。排程腳本把每一步的狀態寫進一個 status 檔。
6. **成果**：跑完後用畫圖腳本產生 `results/expN/` 的圖和表，再寫 `summary.md`（格式見 §4），並在 `results/README.md` 加一節（格式見 §5）。
7. **還沒跑完的成果**：放 `results/expN/partial/`，圖的標題和 `.md` 開頭都要明顯標示 **尚未完成／NOT FINISHED**。
8. **Commit／push**：見 §6。

## 4. `results/expN/summary.md` 的固定格式

```markdown
# expN：<一句話標題>

> 狀態：✅ 完成／🔄 進行中／⏸️ 停止（日期時間、跑了多少）。計畫：`roadmap/expN_<短名>.md`。
> 重畫：`<產生圖和表的指令>`

![expN](fig_expN.png)

## 問題
## 設定        （表格：環境、老師、離線資料、步數、seeds、環境數、學習器、探索、評估）
## 組別        （表格：組、誰執行／怎麼用老師、角色＝實驗組或對照組）
## 結果        （表格：mean ± SD、seeds 數；另附每個 seed 的表或連到 results.md）
## 判讀        （照計畫裡事先定好的標準，逐條寫成立／不成立）
## 結論
## 限制        （seeds 數、天花板、沒有驗證的推測要寫「推測」）
```

規則：
- 數字一律寫 mean ± SD 和 seeds 數。
- 沒有驗證過的原因寫成「推測」。
- 圖檔叫 `fig_<名稱>.png`。
- 原始資料的位置（run root）寫在最後。

## 5. `results/README.md` 每個實驗一節的固定格式

```markdown
## expN：<標題>

| 項目 | 內容 |
|---|---|
| 問題 | 一句話 |
| 任務／設定 | 一行 |
| 狀態 | ✅／🔄／⏸️ ＋ 日期 |
| 主要結果 | 1–3 句，含數字 |
| 詳細 | `expN/summary.md`、`../roadmap/...` |

![expN](expN/fig_expN.png)
```

## 6. Git

- 在 `dev` 上工作，**不要直接動 `main`**。
- push 前一定先 `git fetch origin`，遠端 `dev` 有新的 commit 就先 `git merge origin/dev`。有衝突時要解掉，並確認不會蓋掉隊友的東西；合併後重跑測試，再 push。
- 只 `git add` 自己改的檔案，**不要 `git add -A`**；不要 commit `.env`、`my_commands.txt`、`send_package/`、`runs/`。
- commit 訊息寫清楚做了什麼（實驗編號＋內容）。
- 不要搬動或改名別人正在用的檔案。要搬，先跟隊友說好。
