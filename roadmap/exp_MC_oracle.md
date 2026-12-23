# exp_MC_oracle：Q-filter 動作判別能力之 Monte Carlo Oracle 拆解實驗（Soft Q-BC, `StackCube-v1` `n200`）

> 狀態：📝 研究計畫草稿（2026-12-22），待確認後開始實作與執行。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過、smoke 過才跑正式）。
> 原始資料放 `runs/tmp2/exp_MC_oracle/`；成果放 `results/exp_MC_oracle/`。

---

## 1. 研究問題與假設

### 核心問題
在 `exp6` 的 `n200`（48.8% BC 老師）上，Soft Q-BC 的 hard accept rate $\Pr[\Delta Q_\theta(s) > 0]$ 在 `0.25M` 步（學生尚未打贏老師時）就已驟降至 `~0.10–0.15`。這引出核心問題：

> **Critic $Q_\theta$ 到底能不能正確分辨「這個狀態下老師動作 $a^T(s)$ 比學生動作 $\mu_\pi(s)$ 好還是差」？**

我們要明確拆解三種可能機制：
- **假設 H1（有效判別，含負偏差）**：雖然 $\Delta Q_\theta(s) = Q_\theta(s, a^T) - Q_\theta(s, \mu_\pi)$ 因 OOD 負偏差使平均值偏負，但它在**跨狀態排序上**仍與真實 Monte Carlo 優勢 $\Delta Q^\pi_{\text{MC}}(s)$ 顯著正相關（AUROC 顯著高於 0.5、高分位 bin 的真實優勢顯著高於低分位 bin）。
- **假設 H2（純 OOD 距離懲罰 / 無法判別）**：$\Delta Q_\theta(s)$ 僅反映 $\|a^T(s) - \mu_\pi(s)\|_2$ 的 OOD 懲罰（老師跟學生差越遠、$Q_\theta$ 給越低分），與真實 $\Delta Q^\pi_{\text{MC}}(s)$ 無關或負相關（AUROC $\approx 0.5$）。
- **假設 H3（隨訓練演進）**：早期（`0.25M`）critic 尚未學準、判別力弱；中後期（`0.5M / 1.0M / 2.0M`）隨著 $Q_\theta$ 收斂，判別力提升（或因學生遠強於老師而退化為單純 OOD 懲罰）。

---

## 2. 實驗設計：Twin-Branch Monte Carlo Oracle

### 2.1 Checkpoint 取得（需同時儲存 Actor + Critic）
`exp6` 既有 run 只存 `final_actor.pt`（未存 critic）。因此在 `exp6_sac_lqbc.py` 新增 `--save-full-ckpts 250000,500000,1000000,2000000` 參數，於完全相同的 `exp6` `n200` Soft Q-BC 設定下跑 **2 seeds（`s0, s1`，各 2M 步）**，儲存 4 個關鍵時間點的 `{actor, critic, meta}`：

| Checkpoint | 預期學生 SR（參考 `exp6 n200`） | 對應階段 |
|---|---|---|
| `0.25M` | ~5–15%（< 老師 48.8%） | Accept rate 剛驟降至 ~0.10 的轉折點 |
| `0.50M` | ~35–50%（≈ 老師 48.8%） | 學生追平老師的關鍵交叉點 |
| `1.00M` | ~75–80%（> 老師 48.8%） | 學生已明顯超越老師 |
| `2.00M` | ~92%（>> 老師 48.8%） | 接近收斂、老師幾乎全被過濾 |

### 2.2 探測狀態採樣（Probe States）
在每個 checkpoint，用當前學生政策 $\pi$ 跑全新 rollout 收集 $N = 512$ 個狀態 $s_t$（存下完整的 ManiSkill3 物理狀態 `state_dict` 與剩餘步數 $H - t$）：
- **分層採樣**：將 episode 時間步 $t \in [0, 44]$ 分為三段均勻取樣：
  - 早段 $t \in [0, 14]$（接近／對準方塊）
  - 中段 $t \in [15, 29]$（抓取／抬升）
  - 後段 $t \in [30, 44]$（放置／堆疊）
- 避開 $t \ge 45$（剩餘步數過短、兩邊結果幾乎恆同）。

### 2.3 Twin-Branch Oracle Rollout（配對控制變異數）
對每個探測狀態 $s_t$，利用 `env.unwrapped.set_state_dict(state_t)` 從**完全相同的物理狀態**分出兩條平行分支：
- **Teacher branch**：先執行 $k$ 步老師動作 $a^T$，之後改回學生政策 $\pi$ 跑完剩餘 $H - t - k$ 步。
- **Student branch**：先執行 $k$ 步學生動作 $\mu_\pi$，之後用學生政策 $\pi$ 跑完剩餘 $H - t - k$ 步。

為同時兼顧**嚴格理論定義**與**訊雜比（SNR）**，設計兩組 $k$ 與兩種後續 rollout：
1. **主評估（嚴格 $Q^\pi$ 定義）**：$k = 1$，後續用**隨機學生政策 $\pi$** 搭配 **Common Random Numbers（CRN）**（$M = 16$ 組配對亂數種子，兩條分支在 $t+1 \dots H-1$ 共用完全相同的 Gaussian noise $\epsilon$，大幅壓低估計變異數）。
2. **高訊雜比輔助評估**：$k = 5$（老師連做 5 步再交回學生），以及 $k = 1$ **確定性 $\mu_\pi$** 後續 rollout（$M = 1$，零雜訊）。

真實 Monte Carlo 優勢（對齊 critic 訓練目標 $\gamma = 0.99$）：
$$\Delta Q^\pi_{\text{MC}}(s_t) = \frac{1}{M}\sum_{m=1}^{M}\Big(G^{(m)}_{\text{teacher}}(s_t) - G^{(m)}_{\text{student}}(s_t)\Big), \qquad G = \sum_{\tau=t}^{H-1} \gamma^{\tau - t} r_\tau$$
同時記錄 `success_at_end` 差值 $\Delta \text{SR}_{\text{MC}}(s_t)$ 與動作距離 $d_a(s_t) = \|a^T(s_t) - \mu_\pi(s_t)\|_2$。

---

## 3. 評估指標（拆解「偏差」vs.「排序」vs.「OOD 混淆」）

對每個 checkpoint，將探測狀態分為 **全部狀態** 與 **關鍵狀態（decisive states：$|\Delta Q^\pi_{\text{MC}}(s)| \ge 0.5$，即選錯動作真的會影響結果的狀態）**，計算以下 4 類指標：

| 指標類別 | 具體量測 | 回答的問題 |
|---|---|---|
| **1. 校準與偏差（Bias）** | $\mathbb{E}[\Delta Q_\theta]$ vs. $\mathbb{E}[\Delta Q^\pi_{\text{MC}}]$；Hard gate（$\Delta Q_\theta > 0$）之 **Accuracy / Precision / Recall** | Critic 是否系統性低估老師？Hard gate 放行的動作裡有多少真的比學生好？漏掉多少好老師動作？ |
| **2. 排序判別力（Bias-free）** | **AUROC**（以 $\Delta Q_\theta$ 預測 $\Delta Q^\pi_{\text{MC}} > 0$）、**Spearman $\rho(\Delta Q_\theta, \Delta Q^\pi_{\text{MC}})$** | 扣除負偏差後，Critic 能不能把「老師較好」的狀態排在「學生較好」之前？ |
| **3. 分位數增益曲線（Lift）** | 依 $\Delta Q_\theta$（或 soft weight $w = \sigma(\Delta Q_\theta/T)$）切 5–10 個等頻 bin，畫每 bin 的平均 $\Delta Q^\pi_{\text{MC}}$ | Soft Q-BC 給高權重的狀態，其真實老師優勢是否真的高於低權重狀態？ |
| **4. OOD 距離混淆檢驗** | $\rho(\Delta Q_\theta, d_a)$ 以及**控制 $d_a$ 後的偏相關** $\rho(\Delta Q_\theta, \Delta Q^\pi_{\text{MC}} \mid d_a)$ | Critic 是在估計真實價值，還是單純懲罰「離學生越遠的動作」？ |

---

## 4. 判讀標準（事先定好，跑完不改）

在關鍵狀態（$|\Delta Q^\pi_{\text{MC}}| \ge 0.5$）上，針對 `0.5M / 1.0M / 2.0M` checkpoints：

1. **有真實判別力（支持 H1）**：AUROC $\ge 0.65$ 且 Spearman $\rho \ge 0.25$（$p < 0.01$），且控制動作距離 $d_a$ 後偏相關仍顯著為正（$\ge 0.15$）。
   - 若同時 Hard gate Precision $\ge 0.65$ 但 Recall $< 0.30$ → 說明「**能辨別，但受 OOD 負偏差壓抑**」（這會直接指向後續改進方向：例如去偏 $\Delta Q - \text{median}(\Delta Q)$ 或少量老師資料進 critic）。
2. **無實質判別力（支持 H2）**：AUROC $< 0.55$ 或控制 $d_a$ 後偏相關 $\le 0.05$ → 說明 Critic 無法區分好壞老師動作，Soft Q-BC 的效果主要來自 **Q-scale 自動退火（Mechanism A）** 而非 per-state 過濾。
3. **階段依賴（支持 H3）**：`0.25M` AUROC $< 0.55$，但 `0.5M` 或 `1.0M` 上升至 $\ge 0.65$。

---

## 5. 可選延伸（Stage 2：因果驗證）

若 Stage 1 Oracle 顯示 AUROC $\ge 0.60$，可緊接補跑 **Batch-Shuffled Soft Q-BC**（1 行改動：每步將同 batch 的 soft weights $w_i = \sigma(\Delta Q(s_i)/T)$ 隨機打亂，保留完全相同的全域退火排程與權重分佈，但消除 per-state 對齊）on `n200`（3 seeds），直接驗證該判別力是否真的轉化為訓練效能提升。

---

## 6. 步驟表與預計時間

| 步驟 | 內容 | 過關條件 | 預計時間 |
|---|---|---|---|
| S1 確認 ManiSkill 狀態還原 + 程式碼 | 驗證 `StackCube-v1` `get_state_dict` / `set_state_dict` 決定性重現；在 `exp6_sac_lqbc.py` 加 `--save-full-ckpts`；撰寫 `experiments/exp_MC_oracle_qfilter_oracle.py` 與 CPU 測試 | 狀態還原 0 誤差、CPU 單元測試通過 | 15 分鐘 |
| S2 產生 Full Checkpoints | 跑 `soft_lqbc` on `n200`（2 seeds × 2M 步，2 並發，GPU 1），於 `0.25M / 0.5M / 1.0M / 2.0M` 存 full ckpt | 2/2 完成，與 `exp6 n200` 曲線一致（`2M` SR $\sim 0.90$），8 個 ckpt 皆含 actor+critic | **~35 分鐘** |
| S3 Monte Carlo Oracle 評估 | 對 8 個 ckpt（2 seeds × 4 steps）各跑 $N=512$ 探測狀態 × ($k=1$ CRN $M=16$ + $k=1$ det + $k=5$ CRN $M=16$)，向量化 256 envs on GPU 1 | 無 NaN、CRN 配對正確、產出所有 raw JSON | **~15 分鐘** |
| S4 繪圖與報告 | 產出 `results/exp_MC_oracle/`：`fig_exp_MC_oracle_oracle_summary.png`（AUROC/Spearman/Bias vs steps + 散佈圖 + 分位數 Lift 曲線 + OOD 偏相關）與 `summary.md` | 依 §4 判讀標準給出明確結論 | 5 分鐘 |

- **總預計時間**：約 **1 小時**（GPU 1 執行時間約 50 分鐘）。
