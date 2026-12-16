# EXP_X1｜從未完成的 StackCube 軌跡中挑選值得模仿的動作

> 2026-12-13 更新 · Progress-weighted Self-BC · 3 seeds 先導實驗  
> **執行更新**：X0 通過 31 個測試，X1 核對完成，X2 完成 102,400 步。X3 的 G4 未通過，依原計畫停止，未啟動 X4–X6。[診斷與圖表](../results/exp_x1/partial/summary.md)。下列為原訂計畫與開發清單。
> 本版保留原五組、超參數與 H1–H4 門檻，補上事前預測、可歸因範圍、失敗處理及交接清單。先讀 §1、§4、§7，再按 §8 開發。研究方向 B 對應本實驗，**組別 B** 則是 E1-QB。

## 1. 要做的決策

在 IBRL hard 已經能學會 StackCube 時，用示範學到的進度挑選線上動作，能否讓**學生單獨執行**更快成功，且守住最後的表現？本輪先判斷值不值得擴大研究，再決定怎麼驗證失敗軌跡的價值。

- [exp2](../results/exp2/summary.md) 的弱老師只有 13.9% 成功率，Live Random BC 30% 仍達 0.972 ± 0.018（3M，5 seeds）。局部動作可能值得模仿，隨機 BC 也可能很強。因此保留 C 組。
- [exp4](../results/exp4/stackcube_c5/summary.md) 的短跑診斷顯示老師 bootstrap 對早期學習很重要。五組皆保留 hard bootstrap。原 5M 的 hard seed 0 前 1M 曲線平均 0.704，三點平均達 80% 約 450k，主要觀察 100k–450k。
- [EXP_B1](../results/EXP_B1/summary.md) 的 hard 組 AUC 0.7184 ± 0.0057、終測 0.9251 ± 0.0030，老師執行 0.7354 ± 0.0105（3 seeds）。混合獨立 critic 梯度後終測下降 0.0840 ± 0.0211。X1 固定原 critic，只對 actor 加模仿項。B1 每 50k 評估且另做探測，本輪每 25k 評估，須重跑 A。
- 例子：學生舉起方塊，稍後放偏，整回合最終失敗。D 可以保留舉起時的動作，E 會排除整回合。反例是學生推歪、老師在後四步救回，D 也可能獎勵推歪的那一步。因此要記錄來源和接手事件。

本輪不加入 Dual-Critic、改 Q-filter 探索順序、HER、目標重標記或 recovery policy。E 採用原案的成功回合模仿。PokeCube、PegInsertionSide 留待下一階段。

## 2. 固定設定與公平比較

|項目|本輪設定|
|---|---|
|環境|ManiSkill3 `StackCube-v1`，state 48 維，`pd_ee_delta_pos`，sparse，50 步，`ignore_terminations=True`，最後一步成功為主指標|
|老師|凍結 `bc_demos200.pt`。採獨立驗證 512 回合的 45.9%，選 checkpoint 所用的 128 回合 54.7% 不當基線|
|離線資料|官方 RL demo 200 條共 9,897 列，全部組別預載至 1M FIFO。約 990,103 個線上步後開始覆寫 demo，末段可能全部移出。SBC buffer 不放 demo|
|學習器|TD3，256×256，critic LayerNorm，γ=0.9，lr=3e−4，UTD=0.125，batch 256，10k 開始更新，policy delay 2|
|環境與探索|訓練 256 envs，評估 64 envs。學生 Gaussian σ=0.15 加 20% 隨機動作，老師無雜訊。B 的探測回合關閉探索|
|規模|smoke 五組各 seed 0、200k；正式五組各 seeds 0、1、2、1M，重新初始化。實際步數向上對齊 256，分別為 200,192 與 1,000,192|
|評估|學生獨立、確定性，每 25k 固定 128 回合。訓練結束用最後 actor 另測 512 回合，禁用最佳 checkpoint 選分|
|種子|例行起點 `10000 + 100 × seed`，終測起點 `50000 + 100 × seed`。每批 64 回合再加 1000。相同 seed 各組共用題目，終測不得回饋訓練|
|成本|正式共約 15M 訓練步，另列 smoke 約 1M、X2 驗證 102,400 步及各次評估。X2 不進訓練、不改模型。另報老師執行步、動作查詢、TD target 查詢、SPS、耗時|
|硬體|僅 GPU 1 `GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`，全機本專案最多 3 個 ManiSkill runs。CPU 限核 0–9，長跑 detached，遵守 [AGENTS.md](../AGENTS.md) 和 [CLAUDE.md](../CLAUDE.md)|

## 3. 演算法與資料流

### 3.1 用既有示範建立進度分數 P

1. 按整條 episode 切分 180 條訓練、20 條驗證，seed 0，只用訓練集算正規化與尺度。此切分只檢查進度模型，RL 仍使用全部 200 條。
2. 若第 i 個 transition 首次得到正 reward，第一次成功狀態的索引為 `t* = i + 1`。標籤 `y(t) = min(t/t*, 1)`。實際 t* 中位數 14，範圍 10–42。成功後保持 1，避免用回合時間把已疊好的狀態分成不同進度。
3. MLP 256×2、sigmoid、MSE，凍結後只做推論。取訓練 demo 成功前、視窗完整的五步預測增量中位數 `g = 0.2946369946`。執行時讀 checkpoint 完整精度。P 表示示範進度，不能當成功機率或直接加進 reward。

### 3.2 每個同步回合結束時選列

- 保留每個 env 的 51 個狀態與 50 個 transition，使用真正的最後觀測 `s_50`，排除 auto-reset 後下一局的起點。用實際執行的動作及其老師／學生標記。
- D 對 `t=0…45` 計算 `w_t = clip((P(s_{t+5}) − P(s_t))/g, 0, 1)`。每輪最多 46 × 256 = 11,776 個候選，只存正權重。例：0.20 → 0.35 得約 0.509，下降得 0。每筆只模仿 `a_t`，後四步提供評分資訊。
- 每 12,800 環境步完成一輪。smoke 有 15 輪，正式有 78 輪；尾端不足一輪的 transition 仍進 TD replay，不製造跨回合的 SBC 樣本。
- C、D、E 各有獨立 1M 列 FIFO，滿 128 列才啟動，每次 actor 更新均勻抽 128 列。動作維度取平方和，再對樣本取平均。權重只乘一次，保留原始尺度。
- `L_actor = −mean Q₁(s, π(s)) + 0.5 × mean[w × ||π(s) − a||²]`。RL 與 SBC 分別抽樣。critic 維持原 hard target，取老師與帶 TD3 smoothing 的學生候選之較高 min-twin Q。P 不參與 Q 比較、bootstrap 或評估。

## 4. 五組與各自回答的問題

|組別與 arm|執行及學習規則|角色與比較|
|---|---|---|
|A · `ibrl_hard`|原始 IBRL hard，比較老師與含探索的學生，採較高 Q 的動作。無 SBC|主對照。D−A 估整套方法淨收益|
|B · `d_e1_hboot_nf`|E1-QB，p=0.6×(1−EMA)，每 5 個 episode 一次無雜訊學生探測。無 SBC|策略參考。B−A 看排程、速度和老師成本，不參與 H1–H4|
|C · `x1_rand_sbc`|A 加隨機 SBC。在 **C 自己這一輪** 先用 D 規則算 n 和權重，再從所有有效列均勻無放回抽 n 列，打亂權重分配|隨機對照。D−C 看進度選列和配權的整體效果|
|D · `x1_prog_sbc`|A 加 §3 的五步進度加權 SBC。成功、失敗回合及兩種執行者都可入選|唯一主要實驗組|
|E · `x1_succ_sbc`|A 加成功回合 SBC。只用 `success_at_end=1` 的回合，從 t=0 至第一個正 reward 動作（含），w=1。最後失敗者整條排除|成功模仿對照。D−E 比較兩種完整策略|

**解釋界線**

- C 與 D 學出不同策略後，造訪的狀態會分開。驗證 C 要在同一份輸入上比對 n 和排序後的權重，不能要求兩個獨立 run 的列數一致。C 未匹配動作來源，D 勝 C 仍可能來自更多老師動作。
- E 的啟動時間、可用步數、權重與來源組成都可能不同。D 勝 E 只能支持「進度策略優於成功模仿」。要把提升歸因給失敗片段，須再做 §9 的單因素對照。
- 名稱 Self-BC 在此包含混合策略實際執行過的老師動作。若權重集中於老師，結論應寫成「老師片段模仿」，不能宣稱學生靠自己的失敗學會。

## 5. 事前假設、預測與判讀

### 5.1 量測方式與成功條件

每個 seed 先計算 40 個未平滑成功率的算術平均作 AUC。配對差一律先算同 seed 的差，再報三個差值、mean ± sample SD、正差個數。終測讀 `final_eval.json`，與 `run.json.final_eval` 核對。40 次評估重複使用題目，不能當 40 個獨立 seeds。

到 45.8984375%、50%、80% 的步數取連續三次平均首次達標的**第三個**實際步數。未達者在判讀時記 1M，另列未達數。H1 強用 `1 − mean(T80_D) / mean(T80_A)`，同時報兩組達標個數。現有顯示表的達標者平均只供描述，不能代入此公式。

|假設|預先固定的門檻|能支持的說法|
|---|---|---|
|H1 弱|AUC D−A ≥ +0.05，且至少 2/3 seeds 為正|增加進度 SBC 有實用加速|
|H1 強|AUC D−A ≥ +0.10，或到 80% 平均步數少 ≥30%|大幅加速，另報哪一條達標。不得取代 H1 弱的晉級條件|
|H2|AUC D−C ≥ +0.03，且至少 2/3 為正|進度策略優於隨機配權|
|H3|AUC D−E ≥ +0.03，且至少 2/3 為正|進度策略優於只模仿成功回合|
|H4|終測 D−A 平均 ≥ −0.03|最終能力在預設容忍範圍內，非正式統計等效檢定|

**晉級沿用 H1 弱、H2、H4 同時成立。** H3 單獨報告。三個 seeds 只作 pilot，不以 p 值、單一最好 seed 或換平滑方式改判。若 AUC(A) 恰為 0.72，H1 弱至少要 D=0.77。若終測 A=0.925，H4 至少要 D=0.895。這兩個換算例子隨實測 A 變動。

### 5.2 開跑前預測，以下均為推測

**我的首選預測是 D 早期略快，但 D 與 C 的整段差距可能小於 0.03。** 原因是 exp2 的隨機模仿已有很強的效果，且老師佔執行動作的大多數。此次最有資訊量的比較是 D−C。下表只用於解釋，沒有新增門檻。

|時段或比較|預測|若觀察相反，先查什麼|
|---|---|---|
|0–100k|即使學生獨立評估接近零，C、D 仍可先累積樣本。混合策略可能已成功，E 也可能很早啟動|比較各組首個成功訓練回合、首次滿 128 列與第一次非零 SBC 更新。不能用學生評估代替訓練回合成功|
|100k–450k|D 可能先提升抓取和舉起的一致性，領先 A；C 也可能因簡單模仿而提升|看 D 的權重是否集中在老師、成功後維持姿勢或學生失誤後老師接手的視窗|
|450k–1M|A 可能追上。若 D 持續模仿次佳動作，終測可能受損|比末段 SBC loss、老師權重占比、最後 250k 成功率與獨立終測。若 H4 失敗，先檢查是否過度模仿|
|B 與 A|B 可能減少老師執行步，保留 bootstrap 查詢成本|分開報執行量與查詢量，不能把執行少等同整體成本低|
|D 與 E|D 的機會在混合策略成功稀少時。若 E 很早取得大量成功軌跡，E 可能追平或超過 D|報兩組實際 BC 更新次數與平均權重，避免誤把啟用時間差當成失敗資料效益|

## 6. 要留下哪些證據

### 6.1 現有紀錄

每次評估保留 `train_env_steps`、`eval/success_rate`、`eval/success_once`、`exec/teacher_fraction`、`exec/boot_teacher_fraction`、`train/q_mean`、`perf/avg_sps`。C/D/E 另有 `sbc/rows_added`、`sbc/progress_rows`、`sbc/accept_rate`、`sbc/mean_w`、`sbc/teacher_src_frac`、`sbc/from_failed_ep_frac`、`sbc/rounds`、`train/sbc_loss`、`train/sbc_term`、`train/sbc_batch_mean_w`。SBC 選列統計是**兩次評估間的累計**，訓練 loss 是抽樣讀值。合併視窗時用原始分子與分母。

### 6.2 下輪開發新增的診斷，尚未實作

在 `SelfBCRound.finish` 直接用現有張量做彙總，避免寫出所有觀測。不得改變選列、亂數流、權重或 loss。

|要回答的問題|新增紀錄與驗收|
|---|---|
|誰的失敗片段被挑中？|按執行者 T/S × 結局成功/失敗，分四格記候選數、入選數與 Σw。四格合計應回到總數與總權重。另標出「曾成功但最後失敗」與「從未成功」|
|是否把老師的修正歸功給了學生？|C/D 對學生起手且失敗的入選列，分別記後四步含老師、全為學生的列數與 Σw。例：t 學生推歪，t+1 老師救回，應歸入前者。這是歸因風險指標，無法證明起手錯誤|
|效果是否來自已成功後的停留？|在 C/D 分出首次正 reward 動作之後的入選數及 Σw，首次成功動作本身仍算成功前段|
|不同組真的更新了多少？|記首次啟用步、實際 SBC actor 更新數、TD/actor 更新數及預熱次數。區分新增列的權重與從 FIFO 抽到的 minibatch 權重|
|何時需要停下？|無樣本或分母為零時保留 count=0，比率記缺值並在圖表顯示「無樣本」。不可把它畫成真實 0% 或輸出 NaN|

報表另附固定時窗 `(0,100k]`、`(100k,450k]`、`(450k,1M]` 的描述統計。依第 i 次評估的名義步數 `25k × i` 分段，避免 256 步取整把 100k 的點移到下一段。時窗不參與 H1–H4。

## 7. 執行順序、時間與停止條件

時間從下一次開始修改程式起算。以下是排程估計，實際時間用 smoke 最慢組的吞吐量修正。X2 以後需要另外明確授權 GPU 工作，這次文件更新不啟動任何訓練。

|順序|負責工作與時間預估|過關條件與回報|
|---|---|---|
|X0 · 現在交接|CPU，約 30–60 分。先讀 §8，核對本機差異，再補診斷、檢查與測試|既有 X1、exp2、B1 和新增測試全過，列出修改、測試數、仍需 GPU 驗證的部分|
|X1 · X0 後|CPU，約 2–5 分。核對 §10 的凍結 checkpoint、切分、g、G1|已有 G1 紀錄，雜湊吻合就沿用。輸入不一致先查明，勿覆蓋現有模型|
|X2 · 確認資源後|GPU 1，約 1–3 分。凍結老師各跑 4 輪 × 256 回合。det seed 40000；noise03 seed 41000，動作 σ=0.3 用於增加掉落事件|兩份各 51,200 步、1,024 回合，meta、動作雜訊與真實終態正確。回報兩份成功率，det 約 46% 僅供查錯|
|X3 · 取得兩份檔案後|CPU，約 2–5 分。逐條檢查下方 G1–G4|回報原始數值、事件數及通過與否。任一未過或樣本不足均暫停，不進 smoke|
|X4 · G1–G4 過後|GPU 1，五組 seed 0 各 200k，共兩批，約 10–20 分|通過下方 smoke 檢查才進正式。回報五組 SPS、老師占比、入選率和異常。不得用 smoke 成功率挑組或改門檻|
|X5 · smoke 全過後|GPU 1，五組 × 三 seeds × 1M，最多三組並行，約五批、75–110 分|每批查狀態，最後 15/15 完成且原始資料通過驗證。中斷保留 log 與未完成標記，只補同組同 seed 的無效 run|
|X6 · 正式完整後|CPU，約 15–30 分。重畫、核算配對差、完成結果頁與總表|回報 H1–H4、三個 seeds、成本、限制、下一步，連結見 §10|

### X3 進度模型檢查

|檢查|資料及判準|
|---|---|
|G1 已通過|20 條保留 demo，從開始到首次成功的回合內 Spearman 中位數 ≥0.90。既有中位數 1.000、最小 0.956。僅證明成功示範的順序可預測|
|G2 待驗證|det 的終態 P 區分成功與失敗，AUROC ≥0.85。缺少任一類別無法判讀|
|G3 待驗證|合併兩份的失敗回合。每回合只取首次舉起 ≥2 cm 後首次回到起始高度 +0.5 cm 以內，使用零起算 obs[27]。舉起至落地前最高 P 減落地至後五步最低 P，至少 70% 事件下降 ≥0.2。事件不足 20 個列為證據不足|
|G4 待驗證|det 每回合先平均全部 46 個有效權重（含零），再比較成功與失敗兩類的平均。成功須較高|

G3 不足 20 個時分開報兩份事件數，另訂補樣計畫。若模型辨不出失敗或掉落，先查狀態索引、回合邊界及輸入正規化。若引入失敗 rollout 重訓 P，另立版本、保留獨立驗證資料並記額外互動量。不能用同一批資料修模型又報通過。

### X4 與 X5 的驗收

- **通用**：核對 arm、seed、老師、demo、sparse、GPU UUID、設定、checkpoint、`run.json` completed。smoke / 正式各有 8 / 40 次例行評估，每次 128 回合，步數落在 `[i×25000, i×25000+255]`。終測 512 回合且 seed 正確。數值有限、成功率和老師比例在 [0,1]，異常全零或全一須追查。
- **SBC**：C/D 必有樣本，滿 batch 後須出現非零項。D 的 smoke 各窗平均接受率 1%–60%。C 的每輪數量、權重集合與同輪假想進度挑選一致。E 有最終成功才加入，從未成功可空，但空時無法證明更新路徑正常，另以合成成功回合測試。
- **吞吐量**：保留原 smoke 條件，C/D/E 的平均 SPS 各須 ≥ A 的 85%。若未達，先檢查是否同批、GPU 負載、graph 重捕捉，再於相同並行度複核；原失敗需保留。SPS 不直接當作學習成效。
- **中斷處理**：若資料缺失、NaN、設定不一致或程式錯誤，先記原因及 run 路徑。改動訓練邏輯後重跑 smoke，正式比較不得混合不同版本或只重跑低分 seed。

## 8. 下一位實作者的工作清單

以下是待辦，現有腳本尚未涵蓋所有驗收項。先完成 CPU 部分再交接 GPU。

1. **保護既有工作**。確認 dev、`git status -sb`，比對共用檔差異。此版撰寫時有未提交的 X1、B1 變更。勿 reset、覆蓋或直接以遠端版本取代。保留 `--exp-b1`，X1 不傳此旗標。鎖定執行時的程式快照、基底 commit、命令與檔案雜湊。
2. **選樣與記錄**。[self_bc.py](../experiments/self_bc.py) 補 §6.2；[worker](../experiments/maniskill_exp2_run.py) 確認真實終態、執行者與 final_eval；[core](../experiments/maniskill_core.py) 確認 eager、log_grads、CUDA Graph 三條路徑都只加一次 SBC。檢查評估時 32→30+2 的更新切換和首次滿 batch 觸發的重捕捉，預熱會實際更新參數。使五組採一致更新預算，記錄任何差異。
3. **修補檢查流程**。[進度檢查](../experiments/exp_x1_progress_check.py) 目前將 G3 的 `enough_events` 與 `pass` 分開，合併判讀時須同時要求兩者。[啟動腳本](../scripts/run_exp_x1.sh) 的 smoke 目前未讀取 G1–G4，formal 只看 smoke JSON。以同版本資料封鎖跳關、避免讀到舊 PASS。將待完成的圖文輸出導向 `partial/` 並加標示，不用 `--force`。
4. **核對真實終測與更新**。[smoke 檢查](../experiments/exp_x1_smoke_check.py) 的 `final_eval_sr` 目前取最後一次例行評估，須改讀 512 回合終測。現有 C 僅核窗內數量，E 用 `p_end_success` 代替成功事件，改用明確計數。加入 §7 完整性檢查，對正式資料也驗證。[報表](../experiments/exp_x1_results.py) 補逐 seed 配對差、SD、未達數、診斷及成本，完整性未通過不得輸出正式判讀。
5. **補測後回報**。擴充 [test_exp_x1.py](../experiments/test_exp_x1.py)。用固定小張量測 t=45 可取 s50、t=46 排除、全零進度、C 權重排列與無重抽、E 曾成功後失敗排除、老師接手、四格加總、127→128 列啟用、G3 19/20 事件邊界、缺終測／缺評估、未達 80% 與配對門檻。CPU 無法證明 CUDA Graph 正確，留給 X4。新增診斷前後固定 seed 在 CPU 上入選列與權重須一致。

### 指令索引

由 repo 根目錄執行。**以下依關卡分開使用**。原始資料放 `runs/tmp2/exp_x1-psbc/`。只有明確要求時才開始 GPU 工作，Claude 另遵守 CLAUDE.md 的 GPU 啟動限制。CPU 檢查隱藏 GPU，長時間工作採 detached、綁核、記狀態。使用一次性等待檢查完成狀態，避免反覆輪詢。

```bash
# X0，CPU。包含共用 worker 的回歸測試
PY=$(source .env && echo "$MANISKILL_PYTHON")
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider \
  experiments/test_exp_x1.py experiments/test_maniskill_exp2.py experiments/test_exp_b1.py
```

|步驟|入口|完成證據|
|---|---|---|
|X1|已有 checkpoint，只有另行重建才用 `scripts/run_exp_x1.sh progress`|核對 [progress_model.py](../experiments/progress_model.py) 與 §10，勿原地覆蓋|
|X2|GPU 1，`taskset -c 0-9 scripts/run_exp_x1.sh rollout`|[rollout](../experiments/maniskill_teacher_rollout.py) 輸出 `teacher_rollouts/{det,noise03}.pt` 與各自 JSON|
|X3|CPU，`scripts/run_exp_x1.sh check`|檢查 `progress_check.json` 各欄及 G3 樣本數，不能只看退出碼|
|X4|GPU 1，`scripts/run_exp_x1.sh smoke`|[五組 launcher](../experiments/maniskill_compare.py)，`smoke.status` 為 CHAIN DONE 且 `smoke/smoke_check.json` 通過|
|X5|GPU 1，`scripts/run_exp_x1.sh formal`|`formal.status` 為 CHAIN DONE 且 15 個 `formal/s{seed}-{arm}/` 均驗證成功|
|查詢|CPU，`CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json scripts/run_exp_x1.sh status`|查看狀態與步數。detached 啟動返回 PID 只代表已送出|
|X6|CPU，`scripts/run_exp_x1.sh results`|完成 §10 正式圖表與摘要|

## 9. 看完結果後怎麼走

先判 H4，再判 H1 弱、H2，最後獨立解讀 H3。以下均為後續選項，不加入本輪 15 runs。

|結果|下一個決策|
|---|---|
|H4 未過|先停止擴大。檢查後期權重、學生失誤後老師接手比例及 SBC 與 RL 梯度。下一輪可單獨測試晚期衰減 λ|
|H4 過，H1 弱未過|缺乏實用加速證據。若早期已有提升但後段被抵銷，先拆時段。若早期也無收益，優先查 P 在失敗狀態的辨識力，暫緩擴大|
|H4、H1 弱過，H2 未過|無法證明進度挑選優於隨機。先看 C−A 和資料來源，不直接斷言增益全來自 BC|
|H4、H1 弱、H2 過|符合 exp_x2 晉級條件。先補下列來源與失敗消融，再考慮 5 seeds 和 PokeCube。PegInsertionSide 排在後面。每個任務需重新驗證 P，不能照搬 StackCube checkpoint|
|H3 過或未過|過則值得隔離失敗片段的貢獻；未過則保留 E 作較簡單的候選。兩種情形均不憑 D−E 單獨認定失敗資料有效或無效|

**優先消融**。先在同一份軌跡上驗證選樣，再另跑線上對照。保持 D 在成功回合的選列與權重規則不變，只將失敗回合中的正權重按老師／學生分層，在同來源的有效失敗列上隨機重新分派，保留各層數量與權重集合。D 對此組可檢驗「在失敗回合中挑哪一步」的價值。再加僅刪除失敗回合項的對照，固定成功項的損失分母、更新節奏，檢驗加入失敗訊號的淨效益。這兩個問題分開報告。

若增益集中在老師接手的視窗，下一步才研究 Teacher-Guided Recovery。從相同模擬器狀態分支，比較學生繼續與老師執行 k 步後交回學生的成功率差。只觀察自然接手資料，無法排除老師本來就較常在困難狀態介入。

## 10. 交付與可重現性

|檔案|核對值或交付內容|
|---|---|
|`runs/tmp2/maniskill-stackcube/teachers/bc_demos200.pt`|SHA-256 `572813fa9b7aa9e141126ba4bcadcb6ad147268cc6c7b6e3762f00f6a43aec73`|
|`runs/tmp2/maniskill-stackcube/demos/stackcube_rl_demos200.pt`|SHA-256 `40ef78c77bec2336257edc262d21e30c48a95ca6fd57518dbb037a82e3588699`|
|`teachers/stackcube_progress_demos200.pt`|SHA-256 `a1166cc2dc5df52fb7e20ef07cefaad52e4c9fb40aea285fe0838acbad09d876`，[切分與 G1 紀錄](../teachers/stackcube_progress_demos200.json)|
|`runs/tmp2/exp_x1-psbc/`|原始 log、status、teacher_rollouts、smoke、formal、版本與設定。不要加入 Git|
|`results/exp_x1/partial/`|未完成圖表及文件，圖標題與 Markdown 開頭標「尚未完成／NOT FINISHED」|
|`results/exp_x1/`|通過後保留 progress_check.md、progress_check.json、fig_progress_check.png、results.md、results.json、fig_exp_x1.png、summary.md。依 AGENTS.md §4 寫摘要，末尾列 run root|
|[results/README.md](../results/README.md)|按 AGENTS.md §5 加 exp_x1 狀態、設定、量化結果、代表圖與連結|

**每次交接回報**：完成到哪一關、通過或失敗的具體數值、改了哪些檔案、下一個動作。若需停下，列出是哪一條未過、哪些資料可沿用、重跑範圍。不得以空目錄、單一 seed 或 smoke 分數當正式結果。
