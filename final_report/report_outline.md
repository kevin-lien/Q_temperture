# Final Report 架構（NeurIPS 2026 格式）

Team 10：歐穎榮、連柏宇、梁弘勳、游允赫
依據：`RL final presentation.pdf`（另參照更新後的 19 頁 Google Slides）、`RL Course Final Project Tips Fall 2026.pdf`（課程規定）＋ `q_temperature/results/`、`q_temperature_ibrl/results/` 的數據。
截止：2026/12/30（三）23:59。
搭配檔案：
- `main.tex`：NeurIPS 2026 格式的 LaTeX 工作稿（§4–6 與附錄 D 已填入供核對的內容，其餘待補處以 `\todo{}` 標示）
- `references.bib`：17 篇參考文獻
- `figures/`：報告用圖（已從 results 複製並改名）
- `chatgpt_prompt.md`：給 ChatGPT 的**修稿** prompt（核對數字、抓說過頭的句子、潤稿；內含完整數據表）。課程規定初稿不能由 LLM 寫
- `report_overleaf.zip`：`main.tex` ＋ `references.bib` ＋ `figures/`，可直接上傳 Overleaf（含 `neurips_2026.sty`）

---

## 1. 格式規定（Formatting Instructions For NeurIPS 2026）

| 項目 | 規定 |
|---|---|
| 樣式檔 | 只能用 `neurips_2026.sty`（從 https://neurips.cc 下載），以 `neurips_2026.tex` 當外殼；不能改邊界、字級 |
| 頁數 | 正文最多 **9 頁**（含圖表）。References、Acknowledgments、Checklist、Appendix 不計頁數 |
| 版面 | 文字區 5.5 × 9 inch，左邊界 1.5 inch，US Letter，要有頁碼 |
| 字體 | Times，10 pt、行距 11 pt；段落間距 5.5 pt、不縮排 |
| 標題 | 17 pt 粗體置中，上下各一條橫線（上 4 pt、下 1 pt） |
| 摘要 | 一段；左右各縮 0.5 inch；「Abstract」置中粗體 12 pt |
| 章節標題 | 靠左粗體，只有第一個字和專有名詞大寫；一級 12 pt，二、三級 10 pt；可用 `\paragraph{}` |
| 引用 | 預設載入 `natbib`；作者年份或數字皆可，全文一致；行內用 `\citet`，括號用 `\citep` |
| 圖 | 圖號與說明放在圖的**下方**；寬度用 `\linewidth` 的倍數 |
| 表 | 表號與標題放在表的**上方**；用 `booktabs`，不要直線 |
| 數學 | 不要用 `$$ … $$`，用 `equation` / `align` |
| 參考文獻 | 不編號的一級標題；可縮成 9 pt |
| 附錄 | 接在 References 後面，同一份 PDF，無頁數上限；正文必須不靠附錄就讀得懂 |
| 樣式選項 | 不加選項 = 匿名＋行號（投稿用）；`preprint` = 顯示作者、頁尾 "Preprint"；`final` = camera-ready |

課程規定（Tips 第 52–54、65–80 頁）：
- 英文、正文最多 9 頁（不含 References）、附錄不限；用 NeurIPS 2026 樣式並設成 `preprint`；**不需要 Checklist**。
- 建議章節：Abstract、Introduction、Related works、Problem formulation、（Preliminary）、Method、Experimental result、Conclusion / Discussion；Limitation 可放附錄。
- 至少 3 seeds，報 mean 與信賴區間；各方法的環境步數與調參預算要相同。
- 要有一張 main figure，讓讀者不看文字就懂方法。
- 初稿不能由 LLM 寫；LLM 寫的每一句都要看過、看懂；不要引入新名詞。
- 全文名詞一致；圖表說明要能獨立看懂；要解讀結果，不只報數字；不宣稱無法證明的事。
- 參考文獻只用 `title`、`author`、`booktitle`（或 `journal`、`volume`）、`year`；有會議版就引會議版；不要從 arXiv 或 GitHub 複製 BibTeX。
- 評分項目：Novelty、Relevance、Significance、Coherence、Presentation、Technical Contribution、Soundness、Clarity；程式碼也列入評分。

---

## 2. 論文主軸

**題目（建議）**：An Investigation of Leveraging Weak Teacher Policies in Sparse-Reward Reinforcement Learning
（投影片原題：An investigation on leveraging teacher policy on RL）

**設定**：稀疏獎勵、一個凍結的弱老師（成功率 12–27%）可以線上查詢、學生沒有任何 demo。純 SAC 在 6 個設定全部 0%。

**設計空間（2×2）**：

| | 老師執行動作 | 只加 BC 項 |
|---|---|---|
| 有 soft Q-filter | Soft IBRL | Soft Q-BC |
| 沒有 soft Q-filter | JSRL | Constant BC |

**研究問題與答案**：
**定位**：實證研究（Technical Contribution 中的 Empirical Insights）：在同一骨幹上公平重做既有方法並比較，再用額外實驗解釋成敗。新的部分是問題設定（零 demo、黑盒弱老師）與 Monte-Carlo oracle 的發現。

- Q1：soft Q-filter 能篩出好的老師動作嗎？→ 逐狀態篩選的效益有限。固定權重通常足夠，但弱老師仍需選好權重。
- Q2：該讓老師執行動作嗎？→ 平均而言可先用 BC。BC 老師搭配操作任務時，JSRL 的平均 AUC 最高。

**貢獻（寫進 Introduction 最後一段）**：
1. 在同一個 SAC 骨幹、零 demo 的協定下，對 2×2 的四種方法做統一比較（3 個任務 × 2 種老師來源 = 6 個設定，另有 Adroit Pen）。
2. Soft Q-filter 明顯勝過 hard Q-filter，但用 Monte-Carlo oracle、權重打亂對照、Q 正規化實驗檢查逐狀態篩選和 Q 值尺度兩個可能機制。
3. 平均而言 BC 項（0.656 / 0.623）勝過老師執行（JSRL 0.511、Soft IBRL 0.195），並說明兩種老師執行方法各自的失敗模式。
4. 老師來源（BC 或 RL）會翻轉方法排名：RL 老師讓 BC 項方法變好、JSRL 變差。

---

## 3. 章節架構與頁數分配（正文 9 頁）

| # | 章節 | 頁數 | 內容 | 圖表 |
|---|---|---|---|---|
| — | Abstract | 0.15 | Introduction 的濃縮版，一段 | — |
| 1 | Introduction | 1.1 | 動機、設定、兩類做法與 2×2、Q1 / Q2、貢獻與主要數字 | Fig. 1（main figure）、Table 1（2×2） |
| 2 | Related work | 0.6 | RL＋BC 正則化；老師執行；老師引導與蒸餾；離線資料加速線上 RL。每段說明與本設定的差別 | — |
| 3 | Problem formulation | 0.4 | 明確定義 MDP（狀態、動作、稀疏獎勵、horizon）、目標、老師、限制條件 | — |
| 4 | Preliminaries | 0.3 | SAC；BC 正則化與 Q-filter | — |
| 5 | Methods | 0.9 | 2×2 的直覺；Constant BC、Hard / Soft Q-filter、Soft IBRL、JSRL | Fig. 2（sigmoid） |
| 6 | Experimental results | 4.0 | 6.1 設定與公平性；6.2 Soft vs hard；6.3 Q1；6.4 Q2；6.5 老師來源 | Table 2–4、Fig. 3–6 |
| 7 | Discussion and conclusion | 0.5 | 兩個答案與例外、機制、實務建議、主要限制兩三句、未來方向 | — |
| — | References | 不計 | 17 篇 | — |
| A–E | Appendix | 不計 | Limitations、超參數、老師訓練、額外結果、組員分工 | — |

### 各節要點

**1 Introduction**
- 第 1 段：稀疏獎勵下線上 RL 很難探索；StackCube 上 SAC 跑 3M 步成功率 0%。
- 第 2 段：現實中常有一個不完美的策略（少量 demo 訓的 BC、沒訓完的 RL），但沒有 demo 資料本身 → 「黑盒、凍結、弱老師」設定。
- 第 3 段：兩種用法——(i) 把老師當標籤加 BC 項（可用 Q-filter 決定權重）；(ii) 讓老師直接執行動作（IBRL、JSRL）。→ 2×2。
- 第 4 段：Q1、Q2。
- 第 5 段：貢獻與主要結果數字。

**3–5 Problem formulation、Preliminaries、Methods**
- §3–4：MDP、稀疏獎勵 r ∈ {0,1}、老師 π^T 只能查詢 a^T = π^T(s)、replay 一開始是空的；SAC 的 actor loss L_RL。
- 5.1 Constant BC：L = L_RL + λ·w·‖μ_π(s) − a^T‖²，w = 0.33。
- 5.2 Soft Q-BC 和 Hard Q-filter：ΔQ(s) = min_i Q_i(s, a^T) − min_i Q_i(s, μ_π(s))；hard：w = 1[ΔQ > 0]；soft：w = σ(ΔQ/T)，T = 0.3；權重不回傳梯度。
- 5.3 Soft IBRL：以學生候選動作（暖身後抽樣）計算 Q 差，每步依 sigmoid 機率選老師動作，TD target 也用同樣規則在 s′ 選老師或學生動作 bootstrap；沒有 BC 項。
- 5.4 JSRL：每個 episode 前 h 步由老師執行，h 依課程從 H 遞減到 0；沒有 BC 項。

**6.1 Experimental setup**
- 任務：ManiSkill3 StackCube-v1、PegInsertionSide-v1；D4RL AntMaze-UMaze；（附錄）Adroit Pen。
- 老師：每個任務一個 BC 老師、一個 RL 老師（TD3＋dense reward 早停），成功率都壓在 12–26%。
- 骨幹、超參數全部方法共用；學生評估時不使用老師。
- 指標：AUC（所有評估點成功率的平均，反映學習速度）、last-5（最後 5 次評估的平均）。主表報 mean 與 95% 信賴區間，其餘表報 mean ± SD 並註明 seeds 數。
- 公平性：同骨幹、同步數、同評估排程、同老師；T = 0.3 只在 StackCube 校準一次後固定，Soft IBRL（T = 0.2）與 JSRL 用預設值，沒有任何方法逐任務調參。

**6.2–6.5 Results**
- 6.2 Soft vs hard Q-filter（Fig. 3）比較 5 位 StackCube 老師，每位 4 seeds。前 200k 步 hard 只接受 22–28% 標籤，soft 的平均權重接近 0.5。
- 6.3 Q1（Fig. 4）先問 critic 何時能判斷好動作，再問權重是否過早降低。0.5M 時四個 seeds 的學生成功率 35.4%，低於老師 48.8%，平均權重已降至 0.18。獨立的三個 seeds 得到 39.1% 和 0.183。417/512 是另一個 MC 實驗單一 seed 下用 hard 門檻會拒絕的數量。
- 6.4 Q2（Table 4、Fig. 5）用六組學習曲線解釋 AUC 與 last-5。BC 老師搭配 StackCube、PegInsertion 時 JSRL 領先。投影片比較用的兩個 seeds 與主表的四個 seeds 來自不同批次，詳見附錄 D.1。
- 6.5 老師來源（Fig. 6）換成 RL 老師後 JSRL 的平均 AUC 在三個任務都下降，兩個 BC 方法都上升。不同老師對訓練分布內外狀態的表現差異是假說，並未直接測量。

**Limitations（附錄 A，正文只留兩三句）**
- 限制：每格 3 seeds（Peg BC 的 Constant BC、Soft Q-BC、JSRL 各 4 seeds）；3 個任務；老師強度只看 12–27%；Soft IBRL 用 T = 0.2、Soft Q-BC 用 T = 0.3；Constant BC 對 λ 仍敏感（很弱的老師、小 λ 會失敗）；不同機器的 GPU 物理模擬不完全相同；JSRL 在 BC 老師的操作任務上仍是最好的。

**Appendix**
- A Limitations
- B 超參數表（SAC、各方法、各任務）
- C 老師訓練細節與成功率驗證
- D 額外結果：五個老師的 soft vs hard、Adroit Pen、λ 掃描、Q 正規化、MC oracle 全部 checkpoint、Soft IBRL 診斷（T = 10、老師一起部署）、六組曲線與主表的差異、老師預填與 JSRL prefix ＋ Soft Q-BC
- E 組員分工（Contribution statement）

---

## 4. 圖表清單

| 編號 | 內容 | 檔案（`final_report/figures/`） | 原始位置（`q_temperature/results/`） |
|---|---|---|---|
| Fig. 1 | **Main figure**：學生（actor、critic）、凍結老師、老師動作的兩種用法（執行／當 BC 標籤）、soft Q-filter 作為選用的閘門 | 需自行繪製（`main.tex` 已留位置） | — |
| Fig. 2 | soft 權重 σ(ΔQ/T) | `fig_sigmoid.png` | `talk/fig_sigmoid_T03.png` |
| Fig. 3 | Soft vs hard Q-filter（老師 6.6% 與 48.8%） | `fig_soft_vs_hard.png` | `exp6/fig_exp6_soft_vs_hard_2panel.png` |
| Fig. 4 | StackCube 的成功率與模仿權重 | `fig_early_weight.pdf` | 三個 seeds 曲線與投影片 12 的四個 seeds 觀測點 |
| Fig. 5 | 三任務 × 兩類老師學習曲線 | `fig_benchmark_curves.pdf` | 每條曲線 seeds 0–2 |
| Fig. 6 | BC / RL 老師的平均 AUC | `fig_source_auc.pdf` | Table 4 |
| Fig. 7–11 | 跨任務 BC 比較、StackCube 診斷、Q 正規化、λ 掃描、Adroit Pen | 見附錄 D | Adroit Pen 重畫為 `fig_pen.pdf` |
| Table 1 | 2×2 設計空間 | 文字 | 投影片 8 |
| Table 2 | 任務（觀測／動作維度、horizon、步數） | 文字 | 各 `summary.md` |
| Table 3 | 老師來源與成功率 | 文字 | 投影片 14 |
| Table 4 | 主結果：6 設定 × 5 方法的 AUC | 文字 | 投影片 17，主表使用更新後的數據 |
| 附錄 | λ₂ 掃描、各設定學習曲線、Soft IBRL 曲線、MC oracle 總覽、Q 正規化完整圖 | `fig_lambda_sweep.png`、`fig_curves_0X_*.png`、`fig_ibrl_curves.png`、`fig_mc_oracle_summary.png`、`fig_qnorm_full.png`、`fig_exp6_overview.png`、`fig_stackcube_curves.png` | — |

---

重畫 Fig. 4–6 和 11 需本機的 `runs/tmp2` 與 `results`。在 repo 根目錄使用安裝好 NumPy、SciPy、Matplotlib 的 Python 執行下列指令。

```bash
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json python experiments/plot_report_results.py
```

主表使用各 seed 的 AUC 和樣本標準差計算 Student t 區間。PegInsertion／BC 的 Constant BC 只有彙整數字可用，依 0.5492 與 SD 0.016 估計。Constant BC 的六組平均先取平均再四捨五入，0.656285 顯示成 0.656。

## 5. 待辦事項

1. **自己寫初稿**：照 `main.tex` 每段的註解和 `chatgpt_prompt.md` 第 7 節的數據表寫，寫完再用 prompt 修稿。
2. **畫 Fig. 1（main figure）**。
3. **重畫圖上的名稱**：現有圖裡還有 "soft LQBC"、"RL + const BC"、"n200" 等內部名稱，應改成論文用名（繪圖腳本在 `q_temperature/experiments/`）。
4. **核對 `references.bib`**：作者名單是憑記憶加兩次網路查證寫的，請逐筆到會議頁面確認；DDPGfD、Kickstarting、AWAC、D4RL 目前引 arXiv，請確認沒有會議版。
5. **主表數字與投影片不同**：Peg BC 那格改用 4 seeds 的完整結果（Constant BC 0.549、Soft Q-BC 0.525），六設定平均由 0.647 / 0.627 變成 0.656 / 0.623，結論不變。
6. **結論的強度**：兩個答案都是「平均而言」，正文要寫出例外（JSRL 在 BC 老師的 StackCube、PegInsertion 第一；Constant BC 遇到 6.6% 老師配小權重會失敗）。
7. **補資料**：作者英文姓名與單位、組員分工、Adroit Pen 的環境數與 UTD。
8. **程式碼**：列入評分，繳交方式請向 TA 確認；repo 最好有能重現主表的 README。
