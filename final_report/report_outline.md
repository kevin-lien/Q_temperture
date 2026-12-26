# Final Report 架構（NeurIPS 2026 格式）

Team 10：歐穎榮、連柏宇、梁弘勳、游允赫
依據：`RL final presentation.pdf`（21 頁）＋ `q_temperature/results/`、`q_temperature_ibrl/results/` 的數據。
搭配檔案：
- `main.tex`：NeurIPS 2026 格式的 LaTeX 骨架（章節、公式、Table 1–4、Fig. 2–6 已填好，內文留 `\todo{}`）
- `references.bib`：17 篇參考文獻
- `figures/`：報告用圖（已從 results 複製並改名）
- `chatgpt_prompt.md`：給 ChatGPT 的 prompt（內含本架構的英文版與完整數據表）
- `report_overleaf.zip`：`main.tex` ＋ `references.bib` ＋ `figures/`，可直接上傳 Overleaf（專案內需有 `neurips_2026.sty`）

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

課程報告要顯示組員姓名，建議用 `\usepackage[preprint]{neurips_2026}`（若老師要求匿名或 camera-ready 版面，改成不加選項或 `final`）。
NeurIPS 正式投稿另需填 Paper Checklist；課程是否需要，以老師公告為準（架構中列為選用的附錄）。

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
- Q1：soft Q-filter 能篩出好的老師動作嗎？→ 不能；固定權重的 BC 就夠好。
- Q2：該讓老師執行動作嗎？→ 不必；加一個 BC 項就夠好。

**貢獻（寫進 Introduction 最後一段）**：
1. 在同一個 SAC 骨幹、零 demo 的協定下，對 2×2 的四種方法做統一比較（3 個任務 × 2 種老師來源 = 6 個設定，另有 Adroit Pen）。
2. Soft Q-filter 明顯勝過 hard Q-filter，但用 Monte-Carlo oracle、權重打亂對照、Q 正規化實驗指出：增益不是來自逐狀態篩選，而是 Q 值尺度造成的權重自動退火。
3. 平均而言 BC 項（0.647 / 0.627）勝過老師執行（JSRL 0.511、Soft IBRL 0.195），並說明兩種老師執行方法各自的失敗模式。
4. 老師來源（BC 或 RL）會翻轉方法排名：RL 老師讓 BC 項方法變好、JSRL 變差。

---

## 3. 章節架構與頁數分配（正文 9 頁）

| # | 章節 | 頁數 | 內容 | 圖表 | 對應投影片 |
|---|---|---|---|---|---|
| — | Abstract | 0.15 | 一段：設定 → 2×2 → 兩個問題 → 兩個答案 → 一句機制 | — | 1–3 |
| 1 | Introduction | 1.0 | 稀疏獎勵＋弱老師＋無 demo 的動機；純 SAC 0%、老師 6.6%；RL+BC 與 Q-filter 的想法；「讓老師執行」的另一條路；2×2；Q1、Q2；貢獻 | Fig. 1（設定示意，選用）、Table 1（2×2） | 2–10 |
| 2 | Related work | 0.6 | (a) RL＋BC 正則化：DDPGfD、DAPG、TD3+BC、Q-filter；(b) 老師執行：IBRL、JSRL；(c) 老師引導與蒸餾：TGRL、Kickstarting、DAgger；(d) 離線資料加速線上 RL：RLPD、AWAC、SPReD（本專題的起點） | — | 4–9 |
| 3 | Problem setting and methods | 1.5 | 3.1 設定與符號；3.2 Constant BC；3.3 Hard / Soft Q-filter（Soft Q-BC）；3.4 Soft IBRL；3.5 JSRL | Fig. 2（sigmoid 權重） | 4–9 |
| 4 | Experimental setup | 0.9 | 任務、老師來源、共同 SAC 骨幹、評估指標（AUC、last-5）、seeds、運算資源 | Table 2（任務）、Table 3（老師） | 16 |
| 5 | Results | 3.6 | 5.1 Soft vs hard Q-filter；5.2 Q1；5.3 Q2；5.4 老師來源 | Fig. 3–6、Table 4 | 7、11–19 |
| 6 | Discussion and limitations | 0.6 | 為何 Q 尺度退火就夠；適用範圍；限制 | — | 20 |
| 7 | Conclusion | 0.3 | 兩個問題的答案＋實務建議＋未來方向 | — | 20 |
| — | References | 不計 | 約 20 篇 | — | — |
| A–F | Appendix | 不計 | 超參數、老師訓練、完整數據、額外實驗、組員分工、（選用）Checklist | — | — |

### 各節要點

**1 Introduction**
- 第 1 段：稀疏獎勵下線上 RL 很難探索；StackCube 上 SAC 跑 3M 步成功率 0%。
- 第 2 段：現實中常有一個不完美的策略（少量 demo 訓的 BC、沒訓完的 RL），但沒有 demo 資料本身 → 「黑盒、凍結、弱老師」設定。
- 第 3 段：兩種用法——(i) 把老師當標籤加 BC 項（可用 Q-filter 決定權重）；(ii) 讓老師直接執行動作（IBRL、JSRL）。→ 2×2。
- 第 4 段：Q1、Q2。
- 第 5 段：貢獻與主要結果數字。

**3 Problem setting and methods**
- 3.1：MDP、稀疏獎勵 r ∈ {0,1}、老師 π^T 只能查詢 a^T = π^T(s)、replay 一開始是空的；SAC 的 actor loss L_RL。
- 3.2 Constant BC：L = L_RL + λ·w·‖μ_π(s) − a^T‖²，w = 0.33。
- 3.3 Q-filter：ΔQ(s) = min_i Q_i(s, a^T) − min_i Q_i(s, μ_π(s))；hard：w = 1[ΔQ > 0]；soft：w = σ(ΔQ/T)，T = 0.3；權重不回傳梯度。
- 3.4 Soft IBRL：每步以 σ(ΔQ/T) 的機率執行老師動作，TD target 也用同樣規則在 s′ 選老師或學生動作 bootstrap；沒有 BC 項。
- 3.5 JSRL：每個 episode 前 h 步由老師執行，h 依課程從 H 遞減到 0；沒有 BC 項。

**4 Experimental setup**
- 任務：ManiSkill3 StackCube-v1、PegInsertionSide-v1；D4RL AntMaze-UMaze；（附錄）Adroit Pen。
- 老師：每個任務一個 BC 老師、一個 RL 老師（TD3＋dense reward 早停），成功率都壓在 12–26%。
- 骨幹、超參數全部方法共用；學生評估時不使用老師。
- 指標：AUC（所有評估點成功率的平均，反映學習速度）、last-5（最後 5 次評估的平均）。

**5 Results**
- 5.1 Soft vs hard Q-filter（exp6）：5 個 BC 老師 × 4 seeds；soft 在 5/5 老師勝出；hard 在冷啟動拒絕 70% 以上的老師標籤。→ Fig. 3
- 5.2 Q1（soft Q-filter 能篩選嗎）：
  - (a) Soft Q-BC 對 Constant BC：6 個設定平均 0.627 對 0.647，沒有贏。→ Fig. 4
  - (b) MC oracle：學生（35%）還比老師（49%）差時，權重已降到 0.18、拒絕 417/512 個老師動作；AUROC 0.56–0.64；ΔQ 主要反映動作距離。→ Fig. 5
  - (c) 權重打亂對照：打亂後成績不變 → 逐狀態配對沒有作用。
  - (d) Q 正規化：soft 權重的作用是隨 Q 變大而自動降低 BC 比重；Constant BC 沒正規化時也有同樣效果。→ Fig. 6
- 5.3 Q2（該讓老師執行嗎）：主表（6 設定 × 5 方法）。Soft IBRL 0.195：ΔQ≈0 時變成每步丟硬幣，打斷弱老師的動作序列；AntMaze 學成依賴老師。JSRL 0.511：BC 老師的操作任務上最好，RL 老師與 AntMaze 上崩潰。→ Table 4
- 5.4 老師來源：BC → RL 老師，BC 項方法全部變好、JSRL 全部變差。

**6 Discussion and limitations**
- 限制：每格 3 seeds（Peg BC 兩欄只有 2）；3 個任務；老師強度只看 12–27%；Soft IBRL 用 T = 0.2、Soft Q-BC 用 T = 0.3；Constant BC 對 λ 仍敏感（很弱的老師、小 λ 會失敗）；不同機器的 GPU 物理模擬不完全相同；JSRL 在 BC 老師的操作任務上仍是最好的。

**Appendix**
- A 超參數表（SAC、各方法、各任務）
- B 老師訓練細節與成功率驗證
- C 每個 seed 的完整數據（AUC、last-5）
- D 額外實驗：Adroit Pen（第 7 個設定）、λ₂ 掃描完整表、Q 正規化完整表、Soft IBRL 的 T = 10 與「老師一起部署」評估、老師預填 100K 步、JSRL prefix ＋ Soft Q-BC
- E 組員分工（Contribution statement）
- F（選用）NeurIPS Paper Checklist

---

## 4. 圖表清單

| 編號 | 內容 | 檔案（`final_report/figures/`） | 原始位置（`q_temperature/results/`） |
|---|---|---|---|
| Fig. 1（選用） | 任務設定示意：SAC 3M 步失敗、老師 6.6% | 需自行從投影片第 2 頁截圖 | — |
| Fig. 2 | soft 權重 σ(ΔQ/T) | `fig_sigmoid.png` | `talk/fig_sigmoid_T03.png` |
| Fig. 3 | Soft vs hard Q-filter（老師 6.6% 與 48.8%） | `fig_soft_vs_hard.png` | `exp6/fig_exp6_soft_vs_hard_2panel.png` |
| Fig. 4 | Soft Q-BC vs Constant BC（Peg、AntMaze、Adroit Pen） | `fig_softqbc_vs_constbc_curves.png` | `talk/fig_curves_other_two_lines.png` |
| Fig. 5 | MC oracle：(a) 學習曲線 (b) 接受率 (c) ΔQ 對真實 ΔMC 散布圖 | `fig_n200_curves.png`、`fig_n200_accept_rate.png`、`fig_mc_oracle_scatter.png` | `exp_MC_oracle/` |
| Fig. 6 | Q 尺度機制：BC 佔 actor loss 的比例、AUC 對 BC 權重（有／無 Q 正規化） | `fig_qscale_mechanism.png` | `talk/fig_why.png` |
| Fig. 7（選用） | 6 個設定的長條圖 | `fig_main_bars.png` | `exp_ibrl/fig_exp_ibrl_table.png` |
| Table 1 | 2×2 設計空間 | 文字 | 投影片 9 |
| Table 2 | 任務（觀測／動作維度、horizon、步數） | 文字 | 各 `summary.md` |
| Table 3 | 老師來源與成功率 | 文字 | 投影片 16 |
| Table 4 | 主結果：6 設定 × 5 方法的 AUC | 文字 | 投影片 19 |
| 附錄 | λ₂ 掃描、各設定學習曲線、Soft IBRL 曲線、MC oracle 總覽、Q 正規化完整圖 | `fig_lambda_sweep.png`、`fig_curves_0X_*.png`、`fig_ibrl_curves.png`、`fig_mc_oracle_summary.png`、`fig_qnorm_full.png`、`fig_exp6_overview.png`、`fig_stackcube_curves.png` | — |

---

## 5. 寫作前要確認的事

1. **Peg BC 那一格用哪組數字**：投影片用 n = 2（Constant BC 0.495、Soft Q-BC 0.549）；repo 另有 n = 4 的完整結果（0.549 ± 0.016、0.525 ± 0.067）。prompt 預設主表沿用投影片數字並標註 n = 2，附錄報 n = 4。若改用 n = 4，六設定平均變為 0.657 / 0.623，結論不變。
2. **結論的強度**：「Constant BC is good enough」是平均的結論。兩個例外要在文中寫清楚：JSRL 在 BC 老師的 StackCube、PegInsertion 上是第一名；Constant BC 在很弱的老師（6.6%）配小權重時會失敗。
3. **老師成功率**：同一個老師在不同次評估差 ±3 個百分點（例如 StackCube BC 老師：存檔 15.0%、重測 12.3%）。正文統一用投影片第 16 頁的數字。
4. **Fig. 1** 需要自己截圖；課程是否要 Checklist、是否要匿名，請依老師規定調整。
