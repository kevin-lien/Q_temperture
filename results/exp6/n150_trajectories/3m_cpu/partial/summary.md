# exp6：n150 老師與 soft-LQBC 3M 的固定起點成功軌跡

> **尚未完成／NOT FINISHED：四學習階段比較缺 1M／1.5M／2M。** 本頁 **3M 子比較已完成**：20 條成功軌跡、MP4／GIF／PNG（2026-12-17 22:17，台北時間）。計畫：[`roadmap/exp6_n150_trajectories.md`](../../../../../roadmap/exp6_n150_trajectories.md)。
> 重畫（在 repo 根目錄；job name 請用新名字）：`bash scripts/run_exp6_trajectory_video.sh render n150-3m-redraw --data-dir runs/exp6-n150-visualization/n150-3m-cpu/raw --out-dir results/exp6/n150_trajectories/3m_cpu --formats mp4 gif --dpi 90`

![exp6 n150 3M](fig_exp6_n150_trajectories.png)

[MP4 影片（27.5 秒）](exp6_n150_trajectories.mp4) · [GIF 動畫](exp6_n150_trajectories.gif)

**實際 robot／environment 並排版**：[MP4](robot_scene/exp6_n150_3m_robot_side_by_side.mp4) · [GIF](robot_scene/exp6_n150_3m_robot_side_by_side.gif) · [說明](robot_scene/summary.md)。保留 numbered traces、attempt／success counters，以及成功後繼續運行的 live step。

## 問題

固定相同機器人／方塊初始狀態與堆疊目標，觀察 3M 學生成功路徑相對老師的差異與分散。只有 3M，不能檢驗「從早期模仿逐漸發展出更多多樣性」的時間變化。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill `StackCube-v1`，state、sparse、`pd_ee_delta_pos`，50 control steps（2.5 s） |
| 物理與控制器 | CPU PhysX／CPU inference；與訓練相同的 position-only tensor delta IK 在 CPU 執行；GPU 隱藏，CPU 綁 0–9。原訓練為 GPU physics，因此不是原評估指標的重現 |
| 老師 | `teachers/exp5_demo_count/stackcube_n150.pt`，凍結，確定性，無額外噪音 |
| 學生 | 原 `main/soft_lqbc_n150_s0/final_actor.pt`，實際 3,000,064 training steps，T=0.3、lambda2=1.0；未重訓 |
| 離線資料 | 本次不使用 demo，不更新任何模型 |
| seeds | training seed n=1（0）；固定 reset seed n=1（10003）；每組 10 successful rollouts |
| 起點選擇 | 先依序檢查 teacher seeds 10000–10003；第四個成功，之後兩組都只用 10003，未參考學生表現選 seed |
| 探索 | 老師確定性；學生採 checkpoint learned Gaussian，沒有外加噪音，action seeds 20261218–20261227 |
| 成功／終點 | step 50 的 task success；同一初始堆疊目標，最終座標可在環境容許範圍內不同；不要求 TCP 終點完全相同 |
| 畫布 | 上排 XY、下排 XZ，共用尺度；TCP 實線、cubeA 虛線；成功路徑依序累積 1–10，所有失敗仍計入 attempts |

## 組別

| 組 | 執行策略／老師用途 | 角色 |
|---|---|---|
| Teacher n150 | 確定性凍結 BC，重複同起點 | 老師參考 |
| soft-LQBC 3M | 學生自行執行 SAC samples，沒有老師介入 | 學生比較 |

## 結果

所有 20 個 rollouts 都通過相同初始 observation（收集時計算）、初始 TCP／cubeA／cubeB 位置核對，並在 step 50 成功；位置與動作皆有限，trace 編號與 attempt 連續。

| 組 | 成功數／attempts | TCP 到老師的同時間點平均距離（cm；rollout mean ± sample SD） | 組內成功 TCP 軌跡兩兩平均距離 W（cm） | training seeds / successful rollouts |
|---|---:|---:|---:|---:|
| Teacher n150 | 10／10 | 0.000 ± 0.000 | 0.000 | 1 / 10（確定性重複） |
| soft-LQBC 3M | 10／10 | 3.095 ± 0.360 | 1.517 | 1 / 10 |

老師的十條位置路徑完全相同。學生的 W 是 45 對相依路徑的描述性平均，不是 45 個獨立樣本，也不是多 training seeds 的統計。表中 SD 只跨十次成功 rollout；training seed n=1，無法估 training-seed SD。10／10 是這個條件起點的觀察計數，不能報成整個任務的成功率。

逐項數值見 [`results.json`](results.json)；逐 attempt 的成功狀態、action seed、checkpoint SHA256 與所有原始位置／動作在下方 run root。

## 判讀

1. **成立（3M 子比較）**：兩組均收齊十次 success-at-end，初始狀態一致，未跳過失敗計數；另列四次 teacher 起點搜尋 probes。
2. **已量測**：3M 學生到老師同時間點路徑距離為 3.095 ± 0.360 cm，successful rollout n=10、training seed n=1。
3. **已量測**：學生組內 W=1.517 cm，老師 W=0。
4. **未完成**：缺 1M／1.5M／2M actors，不能比較 D(3M)>D(1M) 或 W(3M)>W(1M)，也不能判定變化是否單調。
5. **不作因果推論**：此單一起點的成功軌跡不能證明模仿與探索機制；速度／時序差異也會影響同時間點距離。

## 結論

在這個固定起點，3M 學生的成功路徑與老師不同且有採樣分散；確定性老師的重複路徑重疊。尚不能驗證多樣性是否隨學習時期增加。

## 限制

- training seed n=1、reset seed n=1，且先挑老師可成功的起點、再只畫成功 rollout，有條件選擇偏差。
- 學生隨機、老師確定性，兩組路徑分散不全然反映策略均值差異；學生使用學得的 Gaussian，沒有另加噪音。
- CPU PhysX 與原 GPU physics 不同；雖使用相同 tensor delta IK 數學，接觸物理仍可能不同。原生 CPU full-pose Pinocchio IK smoke 未成功，這批資料已另行標記保留，未混入本比較。
- 畫面上的 `NOT FINISHED` 指完整學習階段比較未完成，不代表本次 3M 成功軌跡不足十次。

原始資料 run root：`runs/exp6-n150-visualization/n150-3m-cpu/raw/`。最終編碼 log／status：`runs/exp6-n150-visualization/n150-3m-cpu-final/`。
