# FetchPush 重現（fix300）：結果摘要

目標：用公平的設定重現 SPReD 論文（NeurIPS 2025，`docs/spred2509.15981v2.pdf`）FetchPush 的 Fig. 1 和 Table 1。
完整規則與每個設定的出處見 [roadmap_fix300.md](roadmap_fix300.md)。

## 結果（5 方法 × 5 seeds × 1M 步）

![FetchPush 5 seeds](../assets/fix300/fig_fetchpush_styled.png)

| 方法 | 我們 @1M（mean ± SD） | 論文 Table 1 | 第一次到 0.5：我們 | 論文 |
| --- | --- | --- | --- | --- |
| SPReD-E | **1.000 ± 0.000** | 0.984 ± 0.032 | 0.47M | 0.50M |
| RLPD | 0.952 ± 0.052 | 0.968 ± 0.016 | **0.30M** | 0.65M |
| Q-filter | 0.824 ± 0.122 | 0.792 ± 0.016 | 0.73M | 0.72M |
| TD3 | 0.240 ± 0.293 | 0.304 ± 0.272 | — | — |
| AWAC-r | 0.224 ± 0.036 | 0.280 ± 0.076 | — | — |

- 1M 的數值五個方法都落在事先定好的容許範圍內（差距 ≤ max(2×論文 SD, 0.10)），排名和論文一致。
- 曲線形狀和論文唯一的明顯差別：**RLPD 起飛比論文早**（0.30M vs 0.65M），也比 SPReD-E 早。
- 和論文曲線的疊圖：[fig1_vs_paper.png](../assets/fix300/fig1_vs_paper.png)；每個 seed 的原始曲線：[per_seed.png](../assets/fix300/per_seed.png)。

## 做了什麼

1. **找出 RLPD 太強的原因。** 舊設定裡 RLPD、AWAC-r 每個 env step 都更新（RLPD 每步 20 次），
   比作者的訓練迴圈多約 50 倍。論文 Fig. 4 的耗時排除了這種設定，所以改成和其他方法一樣在
   episode 結束時更新（RLPD 20 次、AWAC-r 2 次）。RLPD 起飛點從 0.06M 延後到 0.30M。
2. **定公平比較的規則，跑之前凍結。** 每個設定依序取自：SPReD 論文 → 該方法自己的論文／官方程式
   （RLPD 用最接近的 Adroit 設定）→ 公平原則（五個方法共用同一套任務、demo、HER、評估、seeds）。
   不依結果調參；`repro/audit_fairness.py` 自動檢查 106 項設定。
3. **正式跑。** 和作者一樣用單一環境（serial），5 方法 × 5 seeds 同時在兩張 GPU 上跑，
   每 5000 步評估 25 個 episodes。
4. **本地畫圖與統計。** 每個 seed 先做 trailing 5 點平滑，再算 mean ± SD；1M 的數值用未平滑的最後一次評估。

## 和論文不同的地方（已揭露，未用調參掩蓋）

- **RLPD 起飛較早。** 最可能的原因是 HER：我們讓五個方法共用同一套 HER，但論文沒說作者的 RLPD 有沒有用
  （原版 RLPD 沒有 HER）。可以另外跑「RLPD without HER」驗證，但不會當主結果。
- **Q-filter 的 seed 間差異比論文大**（SD 0.122 vs 0.016），平均值接近。
- **TD3 各 seed 差很多**（有的學會、有的沒有），和論文一樣變異很大。
- 其他未公開的設定（RLPD／AWAC-r 的部分超參數、Q-filter 用 DDPG 還是 TD3）列在 `repro/fidelity-gaps.md`。

## 跑了多久

| GPU | runs | 時間 |
| --- | --- | --- |
| GPU1 | seeds 0–2（15 個） | 2026-12-07 22:18 → 12-08 02:04，**3 小時 46 分** |
| GPU0 | seeds 3–4（10 個） | 2026-12-07 22:17 → 12-08 01:37，3 小時 20 分 |

瓶頸是 CPU（20 核全滿）：每個 run 約一半時間在 MuJoCo 模擬，梯度更新只佔 6–11%；VRAM 只用 3–4 GB／12 GB。

## 怎麼重跑

```bash
# 兩個 tmux，各一張 GPU
WANDB_PROJECT=spred-fetchpush-fix300 bash scripts/train_concurrent.sh --gpu 1 \
  --config configs/fetchpush-fair-serial.yaml --stage formal --seed 0 --seed 1 --seed 2 --method all \
  --run-root artifacts/fix300/formal-seeds012-gpu1
WANDB_PROJECT=spred-fetchpush-fix300 bash scripts/train_concurrent.sh --gpu 0 \
  --config configs/fetchpush-fair-serial.yaml --stage formal --seed 3 --seed 4 --method all \
  --run-root artifacts/fix300/formal-seeds34-gpu0
# 畫圖與表
.envs/spred-fetchpush/bin/python -m repro.report_fix300 \
  --run-root artifacts/fix300/formal-seeds012-gpu1 --run-root artifacts/fix300/formal-seeds34-gpu0 --label final
```

W&B：<https://wandb.ai/kevinboyulien-national-taiwan-university/spred-fetchpush-fix300>
