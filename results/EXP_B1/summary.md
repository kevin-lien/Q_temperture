# EXP_B1：以學生成功率混合雙 critic，StackCube 終測下降 8.40 個百分點

> 狀態：✅ 完成（2026-12-13 21:10，9/9 runs，各 1,000,192 步）。[事前計畫](../../roadmap/EXP_B1_dual_critic.md)。
> 重畫：`PY=$(source .env && echo "$MANISKILL_PYTHON") && CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json taskset -c 0-3 "$PY" experiments/exp_b1_results.py`

![EXP_B1](fig_EXP_B1.png)

## 問題

保留 IBRL hard 的選動作和老師 bootstrap，讓 actor 逐漸採用學生獨立 critic 的梯度，能否學得更快並保留最終成功率？

## 設定

|項目|內容|
|---|---|
|環境|ManiSkill3 StackCube-v1，state，pd_ee_delta_pos，sparse，50 步，忽略提早終止|
|老師|凍結 bc_demos200.pt，既有 512 回合驗證 45.9%|
|離線資料|200 條官方 RL demo，9,897 筆預載入 1M FIFO|
|步數與 seeds|每組 0、1、2，每個 seed 1M 訓練步，向上取整至 256 的倍數|
|環境數|訓練 256，評估 64|
|學習器|TD3 256×256，critic LayerNorm，γ 0.9，UTD 0.125，batch 256，lr 0.0003，10k 開始更新|
|探索|學生 Gaussian σ 0.15 加 20% 隨機動作，老師無雜訊|
|評估|每 50k 固定題目 128 回合，共 20 次。終測另用 512 回合新題目。均為學生獨立、無雜訊，取最後一步成功率|
|訓練探測|每 50k 另取 64 回合，三組各額外 64k 環境步，不入 replay。C 組下一段 α = 0.8α + 0.2 × 探測成功率，初值 0|

## 組別

|組|誰執行與老師用途|角色|
|---|---|---|
|A hard|Q_A 比較老師與學生，TD target 同樣可選老師，actor 最大化 Q_A1|主對照|
|B shadow|同 A，另訓只用學生 bootstrap 的 Q_S，actor 仍只用 Q_A1|計算量對照|
|C dual|執行和兩組 critic 同 B，actor 最大化 (1−α)Q_A1 + αQ_S1|實驗組|

## 結果

各組 mean ± sample SD，n = 3 seeds。AUC 為 20 次未平滑評估成功率的算術平均。[逐 seed 結果與成本](results.md) · [CSV](seeds.csv)

|組|AUC|512 回合終測|老師執行比例|bootstrap 選老師比例|
|---|---|---|---|---|
|A hard|0.7184 ± 0.0057|0.9251 ± 0.0030|0.7354 ± 0.0105|0.5831 ± 0.0149|
|B shadow|0.7184 ± 0.0057|0.9251 ± 0.0030|0.7354 ± 0.0105|0.5831 ± 0.0149|
|C dual|0.6711 ± 0.0186|0.8411 ± 0.0181|0.7321 ± 0.0122|0.5901 ± 0.0165|

A、B 的 60 個例行評估成功率逐點相同，圖中曲線重疊。C 組 seed 0、1、2 的終測分別比 A 低 6.05、8.98、10.16 個百分點。

## 判讀

同 seed 配對差，mean ± sample SD，n = 3。

- **H1 不成立**。C−A 的 AUC 為 −0.0473 ± 0.0136，0/3 為正，未達 +0.03 且至少 2/3 為正的門檻。
- **H2 不成立**。C−A 的終測為 −0.0840 ± 0.0211，低於 −0.03 的容許值。
- **H3 不成立**。C−B 的 AUC 為 −0.0473 ± 0.0136，0/3 為正，未達 +0.03 且至少 2/3 為正的門檻。

## 結論

在這個 benchmark，額外訓練獨立 critic 的 B 組保留了原始表現。把它的梯度依成功率混入 actor 後，C 組三個 seeds 都學得較慢，終測也較低。老師執行比例只降約 0.33 個百分點。

後驗觀察（各段 5 次評估的平均，n = 3 seeds）：最後 250k 的 α 為 0.7871 ± 0.0189，C 組成功率 0.8266 ± 0.0399，A 組 0.9406 ± 0.0095。推測後期獨立 critic 的權重可能過大。下一輪可固定其他條件，只測 α 上限 0.25，並記錄兩個 actor 梯度的夾角與大小。

## 限制

只有一個任務、一位老師和三個 seeds。未做同狀態分支 rollout，Q1 差值無法直接量化老師的因果貢獻。此次僅檢驗一種混合排程。相較舊 exp4，本次三組均另加探測、固定 CUDA Graph 形狀並重跑對照。訓練快照在 Git 目錄外，run.json 的 git_commit 為 unknown，另存 base_commit、source/ 及 source.sha256。

原始資料：`runs/tmp2/EXP_B1/formal/`。Smoke 與排程狀態見 `runs/tmp2/EXP_B1/smoke/`、`runs/tmp2/EXP_B1/status`。
