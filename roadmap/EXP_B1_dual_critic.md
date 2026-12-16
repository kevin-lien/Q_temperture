# EXP_B1 雙 critic IBRL 在 StackCube 的獨立學習能力

2026-12-13 開跑前訂定。沿用 exp4 ibrl-compare 的 StackCube 設定並重跑對照。舊 5M seed 0 僅供背景。

## 問題與假設

保留老師協助的 bootstrap，讓 actor 隨學生能力增加而逐步採用學生獨立 critic，能否加快無老師的成功率提升？兩個 critic 的差是估計量，無法直接證明因果依賴。

## 設定

|項目|設定|
|---|---|
|環境|ManiSkill3 StackCube-v1，state，pd_ee_delta_pos，sparse，50 步，忽略提早終止|
|老師與資料|凍結 bc_demos200.pt（512 回合驗證 45.9%），200 條示範共 9897 筆預載 FIFO|
|訓練|每組 1M 步，seeds 0、1、2，256 envs，TD3 256×256，critic LayerNorm，γ 0.9，UTD 0.125，batch 256，lr 0.0003，10k 開始更新|
|探索|學生 Gaussian σ 0.15 加 20% 隨機動作，原始 hard 選擇，老師無雜訊|
|評估|64 envs，每 50k 步學生獨立無雜訊 128 回合，固定 10000+100×seed。最後另測 512 回合，50000+1000×seed|
|訓練探測|各組每 50k 另取 64 回合學生獨立成功率，獨立種子，僅供訓練排程，不入 replay，不計 1M。另計 64k 探測步|
|資源|GPU 1，最多三個 run，CPU 0–9，原始資料 runs/tmp2/EXP_B1/|

## 組別

|組|角色|更新|
|---|---|---|
|A hard|主要對照|原 IBRL hard，actor 只用 Q_A|
|B shadow|計算量對照|加訓 Q_S，actor 仍只用 Q_A|
|C dual|實驗組|actor 最大化 (1−α) Q_A1 + α Q_S1|

所有組執行只用 Q_A 選老師或學生。Q_A、Q_S 各有兩個 critic 和 target，取 twin minimum。Q_A 的下一步取老師和有 TD3 smoothing 的學生較大值，Q_S 只取相同雜訊的學生。兩者共用 transition、actor 與 mask，各自最小化 TD MSE。α 初值 0，每次獨立探測後更新為 0.8α + 0.2×成功率，下一段生效。固定評估和最終評估均不回饋訓練。

## 判讀標準（固定）

- H1 加速。每 seed 取 20 個未平滑評估成功率平均作 AUC。C−A 平均至少 +0.03 且至少 2/3 seeds 為正。
- H2 保留最終能力。512 回合成功率 C−A 平均至少 −0.03。
- H3 混合梯度的增益。AUC C−B 平均至少 +0.03 且至少 2/3 seeds 為正。三條都過才支持整體假設。
- 次要觀察為老師執行與 bootstrap 比例、Q_A−Q_S、α、耗時與 SPS。報告逐 seed 和 mean ± sample SD。三 seeds 僅作初步證據。

## 步驟與時間

|步驟|過關條件|估時|
|---|---|---|
|環境與實作|確認老師、demo、GPU UUID、無其他 run 衝突，CPU 測試通過|約 15–30 分|
|smoke|三組 seed 0 各 100k，兩次評估、數值有限、老師比例合理、獨立 critic 有更新、最終評估完整|約 3–6 分|
|正式|smoke 全過才跑，三組 × 三 seeds，共 9 runs，detached，逐批寫 status|約 60–100 分，依實測速度調整|
|彙整|逐 run 驗證後產生 results/EXP_B1/ 圖表和摘要，更新總表。未完成的成果僅放 partial/ 並標示尚未完成|約 5 分|

## 執行紀錄與重現

- 2026-12-13 20:21 開始 smoke，20:23 通過，隨後啟動正式 seed 0。執行前工作區已有 EXP_X1 修改，採用本機共用 worker 當時版本。此次訓練快照與雜湊在 `runs/tmp2/EXP_B1/source/`、`source.sha256`。快照在 Git 目錄外，基底 commit 另見 `base_commit`。
- EXP_B1 各組固定每次 32 次 critic 更新的 CUDA Graph 形狀，避免每次評估改形狀重複預熱。首次捕捉前依既有 worker 預熱三次，共 96 次額外 critic 更新。B、C 的獨立 critic 由原 critic 複製初始權重，兩者參數分開，合併 MSE 後使用同一 Adam 的各參數狀態。
- CPU 測試與重畫使用下列指令。GPU 訓練入口為 `scripts/run_exp_b1.sh`，會驗證既有完成批次並避免覆寫。

```bash
PY=$(source .env && echo "$MANISKILL_PYTHON")
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_b1.py experiments/test_maniskill_exp2.py experiments/test_exp_x1.py
taskset -c 0-3 "$PY" experiments/exp_b1_results.py
```
- 2026-12-13 21:10 正式 9/9 完成，三批皆通過驗證。[結果與判讀](../results/EXP_B1/summary.md)。
