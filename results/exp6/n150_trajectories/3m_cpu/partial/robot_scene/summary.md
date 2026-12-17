# exp6：n150 老師與 3M 學生的實際機器人場景並排影片

> 狀態：✅ **3M 場景影片完成**（2026-12-17 22:30，台北；兩組各十條成功軌跡）。完整四學習時期比較仍 **尚未完成／NOT FINISHED**。計畫：[`roadmap/exp6_n150_trajectories.md`](../../../../../../roadmap/exp6_n150_trajectories.md)。
> 重畫（新 job name）：`bash scripts/run_exp6_trajectory_video.sh robot n150-robot-redraw compose --data-dir runs/exp6-n150-visualization/n150-robot-replay-full/cache --out-dir results/exp6/n150_trajectories/3m_cpu/partial/robot_scene`

[MP4 影片](exp6_n150_3m_robot_side_by_side.mp4) · [GIF 動畫](exp6_n150_3m_robot_side_by_side.gif) · [原座標圖與距離統計](../summary.md)

![exp6 n150 實際場景，最後十條軌跡](fig_robot_final_traces.png)

## 問題

在相同初始狀態與堆疊目標下，以實際 Panda／桌面／方塊場景比較 BC 老師與 3M soft-LQBC 學生，並保留每條成功路徑、編號與 attempt 計數。顯示 task success 與 live step，觀察成功後老師仍持續行動而停留在堆疊附近的行為。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | 原 3M 的 `StackCube-v1`、state、sparse、`pd_ee_delta_pos`，50 steps，CPU PhysX + CPU tensor delta IK |
| 渲染 | 真實 SAPIEN 場景、software Vulkan lavapipe、固定同一個 640×512 camera，兩張 GPU 隱藏，CPU 綁 0–9、llvmpipe 四執行緒 |
| 老師 | 凍結 n150 BC teacher，確定性，沿用原保存的動作 |
| 學生 | 原 soft-LQBC n150 seed-0 final actor，3,000,064 training steps，沿用原 learned SAC sampling 所保存的動作 |
| 離線資料／訓練 | 沒有新訓練或更新模型，沒有另挑成功樣本 |
| seeds／數量 | training seed n=1（0）、固定 reset seed n=1（10003）、每組 10 個原成功 rollouts；老師為同一路徑的確定性重複 |
| 重播驗證 | 原動作逐步重播，起始 observation 一致，每步 TCP／cubeA／cubeB XYZ 誤差必須 ≤ 2e-5 m，step 50 必須成功 |
| trace | 真實相機 intrinsic／extrinsic 投影；實線為 gripper TCP、虛線為 red cube；1–10 成功路徑累積保留 |
| attempt／成功計數 | 使用原收集紀錄，失敗不會被刪除；渲染重播不當成新收集 attempts。畫面另列當下 success 與首次成功步數 |
| 影片 | 1280×772、20 FPS、550 frames、27.5 秒；GIF 為 10 FPS 縮小版，無限循環 |

## 組別

| 組 | 執行與畫面 | 角色 |
|---|---|---|
| 左：BC teacher n150 | 原保存的確定性動作，沒有外加成功後移動／探索指令 | 老師參考 |
| 右：soft-LQBC 3M | 原保存的 SAC sampling 動作，沒有老師介入 | 學生比較 |

## 結果

| 組 | 原始成功數／attempts | 畫面最後成功 traces | 重播驗證 |
|---|---:|---:|---|
| Teacher n150 | 10／10 | 10 | 起始觀察一致、XYZ 誤差 0、step 50 成功 |
| soft-LQBC 3M | 10／10 | 10 | 起始觀察一致、XYZ 誤差 0、step 50 成功 |

以上是單一條件起點的計數與驗證，不是全任務成功率或多 seed 的統計。原本的 TCP 距離 mean ± sample SD 與 training-seed／rollout n 見 [3M 軌跡結果](../summary.md)。逐 trace 的首次成功步數見 [`robot_results.json`](robot_results.json)。

老師的十份原動作與 XYZ 路徑完全相同，因此使用相同 RGB 快取，仍依原 attempt 順序保留十個編號；不把它們當成獨立樣本。學生十份重播均個別渲染並核對原路徑。

## 判讀

1. **通過**：實際 robot／environment 場景與原座標軌跡一致，原二十條成功路徑無重播漂移。
2. **通過**：相機相同；每組逐條累積至十個 trace，attempt／success 計數與原始資料一致。
3. **通過**：影片在第一次 task success 後仍繼續至 step 50，未在成功時凍結模擬。
4. **未完成**：沒有 1M／1.5M／2M checkpoint，不能驗證跨學習階段的多樣性變化。

## 結論

此影片將實際機器人動作與持續保留的軌跡放在同一個相機畫面。BC 在成功後仍收到觀察並輸出動作；末段的平移命令接近零、夾爪保持打開，因此停留在完成堆疊的位置附近。確定性 BC 沒有額外探索噪音，task success 也不會自動插入一個「移到其他位置」的動作。這是原策略行為，不是影片在成功時暫停。

## 限制

- training seed n=1、reset seed n=1，且起點先依老師成功選取；不是整體表現結論。
- CPU physics 與原訓練的 GPU physics 不同；本片忠實重播的是前一版已收集、已驗證的 CPU trajectories。
- 路徑是相機校準後加在 RGB 上的 2D overlay，為了可見而不被 robot mesh 遮蔽；不會改變真實環境物理。
- 老師確定性、學生有 SAC sampling；不能把兩組的 spread 差異全部解釋成策略均值差異。
- 為何 BC 學到這個穩態若歸因於示範尾端行為，仍屬推測；這次沒有另檢查示範的終止片段。

原始資料 run root：`runs/exp6-n150-visualization/n150-3m-cpu/raw/`；真實 RGB／重播驗證：`runs/exp6-n150-visualization/n150-robot-replay-full/cache/`；合成 log／status：`runs/exp6-n150-visualization/n150-robot-side-by-side/`。
