# exp6 延伸：n150 soft-LQBC 固定起點／目標的成功軌跡

> 2026-12-17 22:17（台北）：**3M 子比較已完成**，老師／學生各 10 成功／10 attempts，MP4／GIF／PNG 已輸出，見 [`summary.md`](../results/exp6/n150_trajectories/3m_cpu/partial/summary.md)。因本機 GPU 1 UUID 與規則允許的 UUID 不同、且忙碌，改用 GPU 隱藏的 CPU physics／CPU inference，先 smoke 再收集；沒有啟動重訓。**尚未完成／NOT FINISHED**：四學習階段的完整比較仍缺中間 checkpoints。

## 問題／假設

學生早期的成功軌跡是否接近 BC 老師，後期是否增加多樣性？這是 exp6 的延伸，不新增實驗編號。

已檢查 `runs/tmp2/exp6-sac-lqbc/` 的 checkpoint；n150 四個 seeds 只有 3M `final_actor.pt`，原程式只在訓練結束儲存。1M、1.5M、2M 無法從 metrics 還原。若需要全部時期，需另跑一個 seed-0 訓練、存新資料夾；不能冒充原 run 的中間狀態。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | `StackCube-v1`，state、sparse、`pd_ee_delta_pos`，50 steps／episode；本次 3M 視覺化用 CPU physics／CPU inference、GPU 隱藏；原訓練為 GPU physics |
| 老師 | `teachers/exp5_demo_count/stackcube_n150.pt`，確定性，不加噪音 |
| 學生 | exp6 `soft_lqbc` n150，T=0.3、lambda2=1；seed 0，1M／1.5M／2M／3M |
| 中間 checkpoint | 首個跨過門檻的 256-env batch；1M=1,000,192、1.5M=1,500,160、2M=2,000,128、3M=3,000,064 steps；metadata 保留 requested 與 actual |
| 起點／目標 | 預設從 seed 10000 起，先找第一個老師成功的起始狀態，最多 100 個；選擇時不看學生。每次 reset 同 seed，驗證 48-D observation 和初始 TCP／兩方塊位置一致 |
| 成功 | step 50 的 task success，不能用 success once 替代；相同堆疊目標，但實際終點有環境容許的誤差；不強迫 TCP 終點相同 |
| 學生探索 | 預設 `sample`：原 SAC 學得的 Gaussian 分布，不另加噪音；同 attempt 的 action RNG seed 跨時期一致。另可 `deterministic` |
| CPU controller | 預設 `--cpu-ik tensor`：與 GPU 訓練相同的 position-only Jacobian pseudoinverse delta IK，但所有 tensor 與 physics 都在 CPU；原生 CPU full-pose Pinocchio 控制不同，首次 smoke 無老師成功，保留失敗 run 供診斷 |
| 每組數量 | 收集 10 次成功，最多嘗試 500 次；確定性策略若失敗一次即停（重試不會解決）。所有失敗均記錄；不偷偷換到學生容易成功的 seed |
| 視覺化 | 同尺度俯視 XY／側視 XZ；TCP 實線、被搬方塊虛線；顏色／編號 1–10；成功軌跡逐條累積；每 panel 顯示實際 attempt 與 success 數 |
| 輸出 | 原始位置／動作／manifest 在 `runs/exp6-n150-visualization/<name>/raw/`；影片與圖表在 `results/exp6/n150_trajectories/`，未齊四時期或不足 10 次時自動存到 `partial/` |

## 組別

| 組別 | 角色 |
|---|---|
| Frozen n150 BC teacher | 參考；相同起點，確定性重複十次，應重疊，不能當成十個獨立樣本 |
| soft-LQBC 1M／1.5M／2M／3M | 四個學生學習時期，同一訓練 seed、同一起點與目標 |

## 判讀標準（收集前訂好）

1. 先驗證各組的初始 observation 與 TCP／cubeA／cubeB 位置一致，10 個 trace 全部為 success-at-end，attempt 記錄連續且保留所有失敗；任何一項不過，不稱為完整比較。
2. 定義 D：各成功 TCP 軌跡在相同 simulator 時間點到老師平均 TCP 軌跡的平均 Euclidean distance（m）；報告 rollout mean ± sample SD、成功 rollout n、training seed n=1。
3. 定義 W：組內成功 TCP 軌跡兩兩在相同時間點的平均 Euclidean distance（m）。45 對距離不是 45 個獨立樣本。
4. 若 `D(3M) > D(1M)` 且 `W(3M) > W(1M)`，可稱「此固定起點的成功軌跡，描述性地符合遠離老師且變多樣」；不宣稱統計顯著或一般化。中間時期一併呈現，不能隱藏不單調的變化。若缺任一時期／成功數不足，判讀未完成。
5. 學生早期是否「接近」老師僅呈現絕對距離與圖，不事後訂任意接近門檻；本分析無法證明學習機制的因果。

## 步驟與過關條件

| 步驟 | 過關條件 |
|---|---|
| CPU 測試 | reset mismatch、attempt accounting、distance metrics、實際 MP4／GIF 編碼 smoke 通過；不建立 ManiSkill env |
| 訓練 smoke（使用者自行啟動） | 100k 完成、50k／100k actor 能載入、無非有限 metrics；不得覆寫原 exp6 |
| 正式 phase-saving rerun（使用者自行啟動） | 3M 完成，四個 actor 存在且 metadata 正確 |
| 收集 smoke（使用者自行啟動） | 3M actor 收集 1 次成功，輸出可由 render 讀取；嚴格同起點、success-at-end |
| 正式收集 | 老師與四時期各 10 次成功，或如實標出 cap／失敗 |
| CPU render | 產生 MP4（可選 GIF）、最終 PNG、results.json；缺階段／不足成功時標示 NOT FINISHED |

## 預計時間

原 n150 seed-0 run 記錄約 49 分鐘／3M，可作新訓練的粗估，實際依 GPU 1 排程與機器而變；收集時間視早期成功率而定，最多 5×500 episodes（老師成功後通常只需 10）。MP4／GIF 為 CPU 編碼，數分鐘量級，尚未在真實資料上測時。

精確指令見 [`results/exp6/n150_trajectories/README.md`](../results/exp6/n150_trajectories/README.md)。

## 2026-12-17 延伸：真實機器人場景並排影片

> ✅ 完成（2026-12-17 22:30，台北）：[影片與說明](../results/exp6/n150_trajectories/3m_cpu/partial/robot_scene/summary.md)。二十條原成功軌跡重播的 XYZ 誤差為零；MP4 550 frames／20 FPS、GIF 275 frames／10 FPS，皆 27.5 秒；CPU 投影／overlay／隔離測試 3 passed。

使用者要求畫出實際 robot／environment，保留成功路徑編號與 attempt 計數。沿用 3M 的原始二十條成功軌跡及動作，不重訓、不重新挑環境或成功樣本。

- CPU physics + tensor delta IK，SAPIEN 真實場景以 CPU Vulkan lavapipe 渲染；兩張 GPU 都隱藏，CPU 綁 0–9，llvmpipe 四執行緒。
- 以保存的 50 個動作重播每條成功軌跡，核對每一步的 TCP／cubeA／cubeB XYZ 與原紀錄誤差 ≤ 2e-5 m，且 step 50 仍成功；任何不符即停止，不能混入影片。
- 起始 observation 必須與原紀錄一致。若老師動作與完整路徑 hash 完全一致，可重用同一份 RGB 場景快取；畫面仍逐次累積成功編號，十次確定性重複不當成獨立樣本。
- 以相機 intrinsic／extrinsic 將 XYZ 投影到機器人畫面；實線 TCP、虛線紅方塊，成功路徑持續保留，標示 1–10。兩個相機視角與尺度完全一致。
- 頂端顯示每組原始 attempts、成功數、trace 編號、live step 0–50、當下 task success 與首次成功步數；成功後仍播至 step 50，以顯示老師的 hold 行為。重播／渲染次數不額外算成收集 attempts。
- Smoke：一張真實畫面、CPU 投影／overlay／隔離測試、老師與學生各一條完整動作重播與合成 MP4；都過才重播全部十條並輸出正式 MP4／GIF。
- RGB 場景快取與 replay 驗證：`runs/exp6-n150-visualization/n150-robot-replay-*/`；正式影片：`results/exp6/n150_trajectories/3m_cpu/partial/robot_scene/`。
