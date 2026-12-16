# exp5 子實驗 demo-count：expert demo 越少，E1／LQBC 相對 IBRL 是否越有利？（StackCube）

> 狀態：📝 計畫（2026-12-15 22:40 起草）。老師已完成並 push（dev @ 9dfacc6，`teachers/exp5_demo_count/`）；RL **尚未開跑**。
> 母計畫：`roadmap/exp5_bc_teacher_qfilter.md`（符號、方法定義、學習器設定沿用該檔 §2–§4）。規則：`AGENTS.md`。
> 成果放 `results/exp5/demo_count/`，原始 run 放 `${MANISKILL_OUTPUT_ROOT}/exp5-demo-count/n<N>/`（`/tmp2`，不進 git）。

---

## 1. 問題與假設

**情境**：只有 N 條 expert demo。先用這 N 條 demo 以 IBRL 的方式練出「這個 demo 數能達到的最好 BC 老師」，再讓學生做 online RL；學生可以查詢這個老師，replay 一開始也放這 N 條 demo（和 IBRL 論文相同的背景）。

**問題**：N 變少時，我們的方法（E1、LQBC）和 IBRL soft 的差距怎麼變？是否存在一個 N\*，比它少時我們不輸（或贏）IBRL？

已知的兩端（同一個 TD3 學習器）：

| N（replay 裡的 demo） | 老師 | IBRL soft L5 | E1 L5 | LQBC L5 | 來源 |
|---|---|---|---|---|---|
| 200 | BC-25（21.9%，200 條 demo 練的早期快照） | 0.953 | 0.809 | 0.842 | `results/exp5/stackcube_bc25/`（4 seeds × 5M） |
| 0 | 同上 | 0.001 | 0.514 | 0.760 | `results/exp5/stackcube_bc25_nodemo/`（2 seeds × 3M） |

事先寫好的假設（跑完不改；原因都是推測）：

| 代號 | 假設 | 依據 |
|---|---|---|
| H1 | N 越少，「IBRL − E1」和「IBRL − LQBC」的差距越小 | 上表兩端：N = 200 時 IBRL 大勝，N = 0 時 IBRL 崩潰 |
| H2 | 存在 N\* ∈ {50, 75, 100}，N ≤ N\* 時 LQBC 不輸 IBRL | 推測：IBRL 的門控在 Q ≈ 0 時退化成 50% 隨機穿插，demo 越少，Q 越晚有訊號 |
| H3（探索性） | E1 的交叉點比 LQBC 晚（需要更少的 N） | N = 0 時 LQBC 0.760 > E1 0.514 |

---

## 2. 符號

| 符號 | 意義／公式 |
|---|---|
| N | expert demo 數：BC 老師用這 N 條訓練，replay 一開始也放同樣這 N 條 |
| μ_N | 用 N 條 demo 練出的 BC 老師（3×1024 MLP，IBRL recipe），取最高成功率的快照 |
| SR(μ_N) | 老師單獨、確定性執行的**最後一步**成功率（512 episodes，eval seed 90000） |
| x_k | 第 k 次評估的學生成功率（只用學生、確定性、128 episodes，episode 最後一步） |
| Avg | 曲線平均：Avg = (1/K) Σ_{k=1}^{K} x_k，K = 評估次數 |
| L5 | 最後 5 次評估的平均：L5 = (1/5) Σ_{k=K−4}^{K} x_k |
| T_θ | 到達門檻的步數：第一個「最近 5 次評估平均 ≥ θ」的環境步數；θ = 0.6（同 exp5 §5）；沒到達記為最大步數 |
| Δ_A(N) | 方法 A 相對 IBRL 的曲線平均差：Δ_A(N) = Avg(A) − Avg(IBRL soft)，同 seed 配對後取平均 |
| N^T | 老師實際執行的環境步數 |
| N^Q | 老師被呼叫的總次數（執行＋BC 標籤＋TD target bootstrap） |

方法定義（E1、LQBC、IBRL soft）與公式見母計畫 §3.1–§3.3。

---

## 3. 老師（已完成，2026-12-15）

- Demo：官方 StackCube-v1 `rl` demo 的**前 N 條成功 episode**（`exp5_teachers.sh demos stackcube N`），所以 5 ⊂ 10 ⊂ 25 ⊂ … ⊂ 200，每個檔案最後一步成功比例都是 1.0。
- 訓練：`exp5_teachers.sh train`（IBRL recipe：3×1024、ReLU、tanh、dropout 0.5、Adam lr 1e-4、batch 256、200k 步、BC seed 1），38 個快照。
- 挑選：每個快照 128 episodes 篩選（seed 20000）→ 前 5 名用 512 episodes 確認（seed 90000）→ 取確認成功率**最高**的（`pick --targets 1.0 --tolerance 1.0 --candidates 5 --no-write`）。機器：3080 Ti server，GPU 1。

| N | 5 | 10 | 25 | 50 | 75 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|
| SR(μ_N)（最後一步） | 0.002 | 0.000 | 0.010 | 0.066 | **0.150** | **0.240** | 0.377 | 0.488 |
| 曾經成功 | 0.004 | 0.000 | 0.012 | 0.078 | 0.197 | 0.291 | 0.455 | 0.570 |
| 最佳快照（BC 步數） | 1k | — | 13k | 30k | 150k | 150k | 140k | 150k |
| 檔案 | — | — | `stackcube_n25.pt` | `stackcube_n50.pt` | `stackcube_n75.pt` | `stackcube_n100.pt` | `stackcube_n150.pt` | `stackcube_n200.pt` |

檔案都在 `teachers/exp5_demo_count/`（同名 `.json` 記錄成功率、快照、demo sha256）。N ≤ 25 的老師幾乎是 0，不跑 RL。N ≤ 50 時最佳快照在 30k 步以內（過擬合早），N ≥ 75 時在 140–150k 步。

---

## 4. 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`（`mani_skill==3.0.0b21`），state 48 維，`pd_ee_delta_pos` 4 維，sparse，50 步，256 envs（`ignore_terminations=True`） |
| 老師 | μ_N（凍結、確定性、執行時不加雜訊），各 N 見 §3 |
| Replay 裡的 demo | 同樣這 N 條（`${MANISKILL_OUTPUT_ROOT}/demos/stackcube_rl_demosN.pt`），開始前預先放進 replay（`--demo-data`），之後照 1M FIFO 自然淘汰 |
| 學習器 | **沿用 exp5**：TD3、LayerNorm critic 256×256、γ = 0.9、lr 3e-4、UTD 0.125、batch 256、buffer 1M（`maniskill_exp2_run.py` 預設值） |
| 探索 | 高斯 σ = 0.15＋20% 均勻隨機動作（所有組相同） |
| 步數 | 3M 環境步（同 exp5 BC-50 與無 demo 那組） |
| 評估 | 每 50k 步、128 episodes，只用學生；主指標 `eval/success_rate`（最後一步） |
| Seeds | 第一批 seed 0；之後補到 0、1、2 |
| 運算 | 只用 GPU 1；同時最多 3 個 ManiSkill run（3080 Ti 12 GB） |

## 5. 組別

| 組 | arm | 誰執行／怎麼用老師 | 角色 |
|---|---|---|---|
| IBRL soft | `ibrl_soft` | 以 σ((Q(s,a^T) − Q(s,a^L))/0.2) 給老師執行；TD target 同規則向老師 bootstrap | 對照組 |
| E1 | `e1` | 每步以 p = 0.6(1 − s̄) 給老師，s̄＝probe episode 成功率的 EMA | 實驗組 |
| LQBC | `lqbc` | 永遠學生執行；Q-filter 篩過的老師標籤做 BC（λ₁ = λ₂ = 1） | 實驗組 |

---

## 6. 判讀標準（事先定好，跑完不改）

**每個 N 的勝負**（A ∈ {E1, LQBC}，B = IBRL soft，seed 配對；沿用母計畫 §5，seed 數改為 3）：
1. 至少 2/3 個 seed 滿足：T_θ(A) ≤ 0.8 × T_θ(B)（B 沒到而 A 到了也算），**或** L5(A) − L5(B) ≥ 0.05；
2. **而且**沒有任何 seed 的 L5(B) − L5(A) > 0.05。
→ A 贏。反過來同樣規則 → B 贏。都不成立 → 打平。

**交叉點 N\***：把 N 由大到小排（200、150（有跑才算）、100、75、50），A 的判定第一次從「B 贏」變成「打平或 A 贏」的那個 N。若所有 N 都是 B 贏，結論是「在 N ≥ 50 時 IBRL 都較好」；若 N = 200 就不是 B 贏，回報為和 exp5 舊結果不一致（老師不同，見 §9）。

**H1 成立**：Δ_E1(N) 和 Δ_LQBC(N) 隨 N 減少而增加（N = 200 → 100 → 75 → 50 單調，或只有一處反轉且反轉幅度 < 0.03）。

**只有 1 個 seed 的 pilot 不下勝負結論**，只用來決定要不要加 N（例如交叉看起來在 100 和 150 之間 → 加 N = 150）。

另外報告（不參與勝負）：N^T、N^Q、到 θ 時的 N^T；成本表照 exp5 FetchPush summary 的格式。

---

## 7. 步驟

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S0 | 老師（§3） | ✅ 完成 |
| S1 | Smoke：N = 100，三組各 100k 步、seed 0 | 三個 run completed；有 2 次評估；沒有 NaN；E1 的 p 有在動、IBRL 的老師比例在 0–1、LQBC 接受率在 0–1 |
| S2 | Pilot 第一批：N = 100、75，三組 × seed 0 × 3M（同時 3 個；先 N = 100 再 N = 75） | 6 個 run completed |
| S3 | 第二批：N = 50、200，三組 × seed 0 × 3M | 6 個 run completed；依 pilot 決定要不要加 N = 150 |
| S4 | 補 seeds 1、2（所有 N） | 全部 completed |
| S5 | 成果：`results/exp5/demo_count/summary.md`＋圖（主圖：橫軸 N（log），縱軸 Avg 與 L5，三條線；小圖：SR(μ_N) vs N）；`results/README.md` 的 exp5 一節加一行 | AGENTS §4、§5 格式 |

## 8. 預計時間（3080 Ti，GPU 1）

一個 3M run 在 4070 Ti 上約 38 min（同時 3 個）；3080 Ti 要在 S1 實測。粗估每批 3 個 run 約 45–60 min：S2 約 1.5–2 h，S3 約 1.5–2 h，S4（4 個 N × 3 組 × 2 seeds = 24 run）約 6–8 h。

## 9. 限制（事先知道的）

- **N 同時改變兩件事**：老師強度（SR(μ_N)）和 replay 裡的 demo 數。這是刻意的（「demo 稀缺」的自然情境），但交叉若出現，不能直接歸因於其中一個。若需要拆開，在 N\* 附近補兩組：(a) 老師 μ_200、replay 放 N 條；(b) 老師 μ_N、replay 放 200 條。
- 老師和 exp5 舊實驗不同：exp5 的 BC-25／BC-50 是**同一份 200 條 demo**的不同快照；這裡每個 N 都取最高快照。N = 200 的 μ_200（48.8%）和 exp5 的 `stackcube_bc50.pt`（46.7%）接近但不是同一個檔案。
- 隊友的 EXP_B4／B5（flow BC 老師、另一套學習器：γ 0.99、n-step 3、UTD 0.5）在 N = 100、50 時各方法擠在一起；本子實驗用 exp5 的學習器，結果不能直接和 EXP_B 比。

## 10. 變更紀錄

- **2026-12-16 00:10（看過 N = 100、75 的 pilot 後，跑完之前不看結果改判讀規則）**：兩個 N 都是 IBRL soft 領先，所以把下一批從 {50, 200} 改成 {50, 25, 10}（N = 200 延後；N = 10 的老師 SR = 0.000，38 個快照全部 ≈ 0，依規則取最早的 1k 步快照，寫入 `teachers/exp5_demo_count/stackcube_n10.pt`）。另加 **TD3（不用老師，replay 一樣放 N 條 demo，arm `td3`）** 於 N = 100、75、50、25、10：用來分辨「E1／LQBC 比 IBRL 會用老師」和「IBRL 被接近 0% 的老師拖累」。§6 的判讀規則不變；TD3 只作參考，不參與 N\* 的定義。
- 隊友的 EXP_B7（25 demos、老師 0.4%、EXP_B 學習器：γ 0.99、n-step 3、UTD 0.5、1M 步）E1、LQBC 贏 IBRL；學習器不同，不併入本表，只在報告中並列。
- 成果：`experiments/exp5_demo_count_summary.py` 產生跨 N 的表與圖（`results/exp5/demo_count/partial/`），`experiments/exp5_demo_count_plot.py` 產生各 N 的兩欄圖（含 TD3）。
