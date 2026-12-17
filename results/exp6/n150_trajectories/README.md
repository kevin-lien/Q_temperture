# exp6 n150：固定起點／目標成功軌跡動畫

> **3M 子比較已完成（2026-12-17 22:17，台北時間）**：以 GPU 隱藏的 CPU physics／CPU inference 收齊老師與學生各十條成功軌跡（兩組皆 10 attempts），已輸出 [MP4](3m_cpu/partial/exp6_n150_trajectories.mp4)、[GIF](3m_cpu/partial/exp6_n150_trajectories.gif)、[圖表與判讀](3m_cpu/partial/summary.md)。**尚未完成／NOT FINISHED** 指完整四時期比較仍缺中間 checkpoints，沒有重訓。
> 計畫：[`roadmap/exp6_n150_trajectories.md`](../../../roadmap/exp6_n150_trajectories.md)。原 exp6 的 n150 四個 seeds 都只有 3M actor，缺 1M／1.5M／2M。
> CPU 驗證：最新軌跡測試 9 passed、先前 SAC 測試 9 passed；真實 ManiSkill CPU rollout smoke 與正式收集均通過，含相同起點／success-at-end／有限動作與位置檢查。

動畫採世界座標畫布：上排俯視、下排側視，TCP 實線、搬動方塊虛線，共用座標尺度。成功 trace 依序編號 1–10 並保留；每個 panel 顯示 attempt 與已完成的 success 數。失敗軌跡不畫，但計入 attempt 並留在 manifest；因此成功播放間 attempt 數可能跳號。不是相機畫面錄影。

老師為確定性策略，固定同一起點時十次應重疊；預設學生使用 checkpoint 的 learned SAC sampling，沒有另加噪音。`--student-mode deterministic` 可看學生均值，但十次也可能重疊。這兩種模式不能混為同一種多樣性評估。

相同的是完整初始狀態與堆疊目標；成功的最終 cube／TCP 座標不保證完全相同。預設先找第一個老師成功的 reset seed，記錄搜尋嘗試，之後所有學生固定該 seed，不能為學生另挑起點。可以用 `--env-seed 123 --seed-search-limit 1` 指定唯一環境；若老師失敗則如實停止。要比較多個環境，換 job name 與 seed 各跑一次。

## CPU 測試（不建環境）

```bash
source .env
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
taskset -c 0-9 "$MANISKILL_PYTHON" -m pytest -q \
  experiments/test_exp6_trajectory_video.py experiments/test_exp6_sac_lqbc.py
```

## 先看現有的 3M

以下 GPU 指令由使用者自行啟動。launcher 固定且驗證 GPU 1 UUID `GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`，不會採用 `.env` 裡其他 UUID；若目前主機沒有這張卡便拒絕執行，不會自動換卡。launcher 綁 CPU 0–9、detached，先跑 CPU tests，GPU 有其他使用者或已有 3 個 compute processes 時拒絕啟動；不停止既有工作。每次用新 job name。

先做一次成功的收集 smoke：

```bash
bash scripts/run_exp6_trajectory_video.sh collect n150-3m-smoke \
  --student '3M=runs/tmp2/exp6-sac-lqbc/main/soft_lqbc_n150_s0/final_actor.pt' \
  --successes 1 --max-attempts 20
```

正式收集老師與 3M 學生各十次成功：

```bash
bash scripts/run_exp6_trajectory_video.sh collect n150-3m \
  --student '3M=runs/tmp2/exp6-sac-lqbc/main/soft_lqbc_n150_s0/final_actor.pt'
```

查看 `runs/exp6-n150-visualization/n150-3m/collect.status`，出現 `DONE` 後再 CPU render。`DONE` 表示程式結束；是否各組收齊十次，須看 `raw/manifest.json` 的 `status` 與 `panels`（未齊仍能渲染，會標示未完成）。

```bash
source .env
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
setsid nohup taskset -c 0-9 "$MANISKILL_PYTHON" experiments/exp6_trajectory_video.py render \
  --data-dir runs/exp6-n150-visualization/n150-3m/raw \
  --out-dir results/exp6/n150_trajectories/3m \
  --formats mp4 gif --dpi 60 > runs/exp6-n150-visualization/n150-3m/render.log 2>&1 < /dev/null &
```

只有 3M 的比較自動輸出到 `results/exp6/n150_trajectories/3m/partial/`，圖和結果標示 `NOT FINISHED`，不冒充完整時期比較。GIF 較耗 RAM，建議用 MP4；去掉 `gif` 可只產影片。

## 補齊四個時期（另行重訓）

先 smoke：

```bash
bash scripts/run_exp6_trajectory_video.sh train n150-phase-smoke \
  --max-steps 100000 --save-at-steps 50000 100000
```

確認 `train.status` 為 `DONE`，`train/run.json` 為 completed、`train/metrics.jsonl` 無非有限數字、50k／100k actor 存在後，另開正式 run：

```bash
bash scripts/run_exp6_trajectory_video.sh train n150-phases-s0
```

約 3M steps 完成後，phase actors 在 `runs/exp6-n150-visualization/n150-phases-s0/train/`。它們是新訓練的時期快照；不是舊 run 的遺失 checkpoint，也不是能恢復訓練的完整 checkpoint。實際步數寫在 metadata 和畫面上。

```bash
bash scripts/run_exp6_trajectory_video.sh collect n150-all-phases \
  --student '1M=runs/exp6-n150-visualization/n150-phases-s0/train/actor_1000000.pt' \
  --student '1.5M=runs/exp6-n150-visualization/n150-phases-s0/train/actor_1500000.pt' \
  --student '2M=runs/exp6-n150-visualization/n150-phases-s0/train/actor_2000000.pt' \
  --student '3M=runs/exp6-n150-visualization/n150-phases-s0/train/actor_3000000.pt'
```

完成後將前述 render 指令的 `--data-dir` 改成 `runs/exp6-n150-visualization/n150-all-phases/raw`、`--out-dir` 改成 `results/exp6/n150_trajectories/all_phases`，log 改至該 job 目錄。四階段齊全且每組十次成功才不加 `partial/`。

## 輸出與限制

- `manifest.json`：checkpoint 路徑／SHA256／metadata、實際起點、seed 搜尋 probes、所有 attempt 的成功與失敗、action RNG seed、停止原因。
- `trajectories.npz`：每個 attempt 的 TCP／cubeA／cubeB XYZ 和實際 action，含失敗；51 個位置點、50 個動作。
- `exp6_n150_trajectories.mp4`／`.gif`：逐條累積的成功軌跡；`fig_exp6_n150_trajectories.png`：最終總圖。
- `results.json`：成功 TCP 到老師的時間對齊距離（rollout mean ± sample SD、n）、組內兩兩平均距離、attempt 數；只描述同一固定起點，training seed n=1。不是整個任務的成功率或多 seed 統計。

此資料受「老師可成功的起點」與「只看成功」雙重條件選擇影響。早期學生可能在同一起點無法收齊十次；程式會保留不足的結果，不偷換環境、不偽造成功。沒有實際收集前，無法斷言後期軌跡更分散，也無法斷言早期接近老師。

## 本機 CPU 收集

若本機沒有規則指定的 GPU UUID，可使用 `collect-cpu`，此模式不查詢或使用 GPU，CPU 綁核且 detached；兩種策略皆以相同 CPU physics 比較，不能當成原 GPU 評估成功率的重現。

`--cpu-ik tensor`（預設）將訓練使用的 position-only tensor delta IK 演算法放在 CPU 上執行。ManiSkill 原生 CPU 的 Pinocchio full-pose IK 是另一種控制行為；首次 smoke 在 100 個種子中沒有老師成功，不能直接替代訓練控制器。`--cpu-ik native` 保留供診斷。`manifest.json` 記錄 physics、policy device、IK backend，避免混用兩者。

```bash
bash scripts/run_exp6_trajectory_video.sh collect-cpu n150-3m-cpu \
  --student '3M=runs/tmp2/exp6-sac-lqbc/main/soft_lqbc_n150_s0/final_actor.pt'
```

其狀態檔為 `runs/exp6-n150-visualization/n150-3m-cpu/collect-cpu.status`；render 指令改用該 job 的 `raw/`。

本次最終重畫命令（使用 `render` mode 自動 GPU 隱藏、detached、CPU 綁核、寫 status）：

```bash
bash scripts/run_exp6_trajectory_video.sh render n150-3m-redraw \
  --data-dir runs/exp6-n150-visualization/n150-3m-cpu/raw \
  --out-dir results/exp6/n150_trajectories/3m_cpu --formats mp4 gif --dpi 90
```

## 實際 robot／environment 場景（並排）

2026-12-17 22:30（台北）已完成真實 SAPIEN 相機畫面的 Panda／桌面／方塊並排比較，老師在左、3M 學生在右：[MP4](3m_cpu/partial/robot_scene/exp6_n150_3m_robot_side_by_side.mp4)、[GIF](3m_cpu/partial/robot_scene/exp6_n150_3m_robot_side_by_side.gif)、[圖與說明](3m_cpu/partial/robot_scene/summary.md)。程式：`experiments/exp6_robot_video.py`。CPU 投影／overlay／GPU 隔離三項測試、真實場景 smoke、二十條原軌跡的重播驗證均通過，XYZ 誤差為零；每組保留十個成功 traces 與原始 10 attempts。

沿用原 3M 收集的動作與成功樣本，逐步比對 TCP／cubeA／cubeB XYZ（容許誤差 2e-5 m）與最後成功狀態；不是另換環境收集新的成功。attempt 數使用原始紀錄。固定同一相機，透過實際相機矩陣將 TCP 實線／紅方塊虛線投影到 RGB 上，路徑與 1–10 編號在成功後保留。另顯示 live step、task success、首次成功步數，成功後仍繼續到 step 50。

本次使用的命令（重跑請換新的 job name／cache 路徑）：

```bash
bash scripts/run_exp6_trajectory_video.sh robot n150-robot-replay-full record \
  --data-dir runs/exp6-n150-visualization/n150-3m-cpu/raw \
  --out-dir runs/exp6-n150-visualization/n150-robot-replay-full/cache

# 等上面的 robot.status 出現 DONE，scene_manifest.json 為 complete 再合成：
bash scripts/run_exp6_trajectory_video.sh robot n150-robot-side-by-side compose \
  --data-dir runs/exp6-n150-visualization/n150-robot-replay-full/cache \
  --out-dir results/exp6/n150_trajectories/3m_cpu/partial/robot_scene
```

此模式兩張 GPU 都隱藏，使用 CPU PhysX、tensor delta IK 與 Vulkan lavapipe；CPU 綁 0–9、llvmpipe 四執行緒，detached 並記錄 status。每條影片的 RGB 與 success flags 在 scene cache，另保留原 raw actions／XYZ。
