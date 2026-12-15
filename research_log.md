# Research log：IL + RL（少量示範 + 線上互動）

協定：`roadmap/exp5_protocol.md`（凍結）。相關方法摘要：`docs/related_methods.md`。

## 調參次數表
| 方法 | 調參次數 | 內容 |
|---|---|---|
| RLPD（baseline） | 0 | |
| IBRL（baseline） | 0 | |
| 新方法 | 0 | |

## 已知（來自 exp0–exp4，線上老師設定，不是 demo 設定）
- 老師的價值主要來自曝光（state distribution），用 Q 挑誰執行不比隨機好（exp2、exp4 C5）。
- IBRL 強在 TD target 的 bootstrap；沒有 bootstrap 時稀疏獎勵任務（PokeCube）critic 會塌（exp4）。
- Live BC 標籤用隨機 30% 接受比 Q-filter 好；BC 權重太大會把學生拉向弱老師（exp2 StackCube ablation）。
- 老師執行比例隨學生成功率退場（E1）在 FetchPush 划算，在 StackCube 沒贏 Live BC（exp3、exp4）。

## Phase 0
- 2026-12-14 02:30 協定確認。demo 下載中。GPU 被 Exp 4 佇列佔用（2 run，6.7/8 GB），PhysX 在剩餘記憶體下無法建立新 env（CUDA error 700），GPU 工作等佇列空出。

## 迴圈紀錄
（格式：[輪次] 想法 / 預測 / 實驗設定 / 結果 / 結論 / 下一步）
- 2026-12-14 03:58 使用者指示終止 Exp 4（不是這個研究需要的），GPU 釋出。
- 2026-12-14 04:00 **發現既有 demo 轉檔 bug**：`maniskill_demos.py` 用 set_state 後 get_obs 讀觀測，接觸相關特徵（is_grasped，PickCube 第 18 維）永遠是 0，在 PickCube 10 條 demo 上 92% 的步與真實觀測不符。改成從初始狀態依序重播動作。exp4 C5/C6 用舊轉檔的 StackCube demo（IBRL 的 BC 老師與 replay 預載）可能受影響，待使用者決定要不要重跑。
- PegInsertionSide 官方 RL demo 只有 pd_joint_delta_pos（8 維），該任務改用此控制模式（roadmap 已註記）。
- 2026-12-14 05:30 **第二個 demo bug**：官方 RL demo 的動作未裁切（PickCube 29% 的步 |a|>1，最大 4.0），而 ManiSkill controller 一律先 clip 到 [-1,1]。tanh actor 無法擬合這些目標，BC 老師（PickCube 10 條，IBRL 配方）200k 步成功率 0.000、loss 0.57。轉檔改成存 clip(a)（與環境實際執行完全相同）。exp4 舊的 StackCube demo 也有同樣問題（8.6% 的步）。校準與 BC 全部重跑。
- 05:21 另一個 agent 第三次重啟 Exp 4（exp4-queue3.sh），GPU 超載導致校準 run 卡住 1 小時；再次停止，留下 STOP_EXP4_README.md。
- 05:30 demo 轉檔完成（裁切動作、依序重播、重播失敗丟棄）：PickCube 10/50 條各丟 0/2；StackCube 前 80 條官方 RL demo 在我們的物理下有 30 條重播失敗（37%，堆疊對微小漂移敏感；末端位置誤差最大 0.018），有「偏向穩健 demo」的選擇偏差，所有方法共用同一份資料所以比較仍公平；PegInsertionSide 10/50 各丟 1，需依 `episode_seed` 重建場景（peg 幾何每回合不同）。PegInsertionSide 檔內的 `obs` 只是 (51,) 的佔位純量，不是觀測，先前「obs 差 2.4」是比較到佔位值，無事。
- 21:45（系統時鐘在 05:38 跳回 21:38，之後紀錄用新時鐘）PickCube 10 條 demo 的 BC 老師（IBRL 配方）：在 demo 上 MSE 7e-5（擬合完美），但 rollout 成功率 0.2%（512 episodes）；32 env 診斷：抓到 16%、放到位 0%。典型 covariate shift：PPO 專家的動作很小（|a| 平均 0.075）、10 條只覆蓋 500 個狀態。這是 IBRL 在 10 條 demo 下的真實起點（IBRL 論文自己也說 BC 品質差會拖慢初期），不是 bug。50 條待看。
- 21:53 PickCube 50 條 BC 老師：512 episodes 成功率 18.6%（選 checkpoint 用的 128 episodes 為 30.5%）。
- 22:30 BC 老師全部完成（512 episodes）：PickCube 0.2%/18.6%，StackCube 0%/2.5%，PegInsertionSide 0%/1.2%（10/50 條）。**使用者決定改用官方 motion-planning demo**（統一 pd_ee_delta_pos）。校準佇列停止（RLPD 256 envs/UTD 0.125 兩個 seed 500k 步成功率都是 0；64 envs/UTD 0.5 只有 153 sps，1M 步要 1.8 小時超過預算）。下一步：先把 RLPD 更新改成 CUDA graph（TD3 已有），再用新 demo 重做校準。
- 22:40 RLPD 更新改成 CUDA graph：64 envs/UTD 0.5 的更新期吞吐 91 → 545 sps（6×），學習曲線指標一致。
- 23:15 **協定更新（使用者決定）**：demo 改用官方 motion-planning demo（replay_trajectory 轉控制模式，PickCube 150/150、StackCube 149/150、Peg→pd_ee_delta_pose 136/150 成功）；horizon 改 100/200/300；Peg 用 pd_ee_delta_pose。GPU 重播篩選後：PickCube 10/50 丟 3/5，StackCube 丟 1/13；Peg 在 GPU 物理下重播幾乎全失敗（插入對 CPU/GPU 物理差異敏感），改用 CPU 後端重播產生 demo（demo 本來就是 CPU 物理錄的，ManiSkill 官方 demo-RL 基線也是這樣用）。舊的 RL-demo BC 老師移到 runs/teachers/rl_demos_old/。校準（RLPD、StackCube MP 10 條、H=200）與 BC 老師重新開跑。
- 01:05 **MP demo 的 BC 老師也幾乎全是 0**（512 episodes）：PickCube 0.4%/0.4%，StackCube 0/0，Peg 0.2%/0（10/50 條），訓練 loss 3e-4。MP demo 的 xyz 動作平均只有 0.037（滿刻度 1），RMSE ≈0.009 相當於 25% 的相對誤差，77 步累積後失敗（推測，待診斷）。StackCube 校準：RLPD 三種設定 500k 步全為 0，無法用來選 UTD；吞吐 256/0.125=890 sps、64/0.5=430、32/1.0=250（1M 要 67 分鐘，超過預算，淘汰）。改在 PickCube 50 條上校準 (256,0.125) vs (64,0.5)。
- 01:10 BC 診斷（PickCube 50 條 MP）：demo 上每維 RMSE 0.004–0.007（動作平均 0.037）；rollout 會接近方塊（tcp–cube 0.17→0.07）、抓到 25%，但從未放到目標。pipeline 正確，是 MLP BC 在少量 MP demo 下的 compounding error。IBRL 的 BC 老師就用這個（IBRL 配方，不另外調）。
- 2026-12-14 10:10 校準定案（算 baseline tuning 1 次，所有方法共用）：PickCube d50 RLPD 500k 步，
  64 envs / UTD 0.5：s0, s1 最終 0.995（到 0.9 需 325k 步）；256 envs / UTD 0.125：s0 0.005（s1 因筆電睡眠卡住 9.5 h，中止）。
  StackCube d10 兩組皆 0。結論：**全部 Phase 0 與後續方法固定 64 envs / UTD 0.5**，1M 步約 25–35 分（插電）。
  並行 2 個 run（8 GB 夠）。圖：runs/exp5/calib/results_pick/fig_curves.png。
- 2026-12-14 10:12 Phase 0 啟動（runs/exp5/run_phase0.sh，detached）：順序 StackCube → PickCube → Peg，各 d10, d50，
  arms rlpd + ibrl_soft，seeds 0–4，1M 步。狀態：runs/exp5/status.log；各組 log runs/exp5/phase0_<task>_d<N>.log。
- 2026-12-14 19:20 **v1 Phase 0 分析（StackCube d10，RLPD／IBRL soft 各 4 seeds × 1M，資料 `runs/exp5/v1_mp_bc/`）**：成功率 20 次評估全部 0.000。
  RLPD：Q≈1.3–1.8、critic 正常（demo 的 46 個 reward=1 transition 經對半取樣撐住 Q），線上從未成功 → 純探索失敗。
  IBRL：Q→0、critic loss→0、teacher fraction 恰 0.50：1071 筆 demo 預載進百萬級 buffer 被稀釋到 0.1%，critic 塌到 Q=0，soft 選擇變丟銅板；BC 老師 0% 等於沒老師（推測，未做 ablation）。
  IBRL 每步詢問老師（1M query）。13:45 筆電關機、19:04 重開到新核心沒有 NVIDIA 模組 → seed 4 在 600k 被殺。
- 2026-12-14 19:40 **協定 v2（使用者決定）**：老師改為 ~30% RL（TD3）老師，示範改為老師 rollout 的前 N 條成功 episode；IBRL 直接用 RL 老師。v1 停止。
  StackCube：`teachers/stackcube_18pct.pt` 在 H=200 評 512 episodes = **0.352**（H=50 時 0.139），採用為 stackcube_30pct；`stackcube_40pct.pt` H=200 = 0.643（太強）。
  PickCube（H=100）、Peg（H=300，pd_ee_delta_pose）TD3 dense 老師訓練中（視窗 0.22–0.38；`runs/exp5/run_teachers.sh`，log `runs/exp5/teachers_rl/*.log`）。
  Phase 0 v2 driver `runs/exp5/run_phase0_v2.sh` 會等老師就緒後自動收 demo、跑 StackCube → PickCube → Peg。新程式：`maniskill_teacher_demos.py`、`maniskill_eval_teacher.py`；`maniskill_teacher.py` 加 `--max-episode-steps`。
- 2026-12-14 20:10 **協定 v3（使用者決定，與團隊 exp5 對齊）**：`git pull`（dev 39e2b1c → ee85710）帶來隊友的 BC 老師 `teachers/stackcube_bc25.pt`（0.219）、`stackcube_bc50.pt`（0.467）、`fetchpush_bc25/50.npz`、JSRL 實作（`repro/jsrl.py`，arms `jsrl_random`、`jsrl_curriculum`）與計畫 `roadmap/exp5_bc_teacher_qfilter.md`。
  使用者選擇：老師全改隊友的 BC 老師；horizon 改回 50；demo 用 200 條官方 RL demo；學習器／預算改隊友的 3M 步、256 envs／UTD 0.125、3 seeds；任務只剩 StackCube × {bc25, bc50}。v2 老師訓練（PickCube 70 萬步 sr 6%）中止。
  合併時工作區有另一個 agent 的 Exp 4（OQ-EMA）未提交程式，與隊友的 JSRL 衝突（`maniskill_core.py`、`maniskill_exp2_run.py`、`repro/execution.py`、`repro/run_exp2.py`）；這四個檔採隊友版本並重套我的 Exp 5 修改（`--max-episode-steps`、`sim_backend`、RLPD CUDA graph）。Exp 4 的程式完整保存在 `git stash`（stash@{0}、stash@{1}）。`test_maniskill_exp2.py` 13/13 通過。
  200 條 demo 用修正後的 `maniskill_demos.py` 轉（與隊友老師訓練用的舊轉檔內容不同：舊版 is_grasped 永遠 0、動作未截斷），記為已知差異。
- 2026-12-14 20:50 200 條 RL demo 轉檔完成：`runs/demos/stackcube_rl_demos200.pt`，200 條成功 episode、9917 transitions（隊友舊檔 9897）；前 336 條中 **136 條在我們的物理下重播失敗被丟掉**（舊轉檔用 set_state 不會丟）。
  Smoke（bc25，20k 步）：rlpd、ibrl_soft、jsrl_curriculum 都正常（JSRL 第 0 段 prefix=50 = 老師全程）；3 個 run 同時開 256 envs 會 PhysX OOM（error 700），所以並行數固定 2。
  **Phase 0 v3 啟動**（`runs/exp5/run_phase0_v3.sh`）：bc25 → bc50，各 3 arms × 3 seeds，3M 步，預估每 run 約 50 分、共約 8 小時。

## [Phase 0 v3 監看 2026-12-15 00:50] bc50 老師下 IBRL 全程 0 成功 — 待釐清
- 現況：bc25 9 run 完成；bc50 s0 三 arm + s1 RLPD 完成，s1 IBRL/JSRL、s2 三 run 進行中。
- 異常：bc50/s0-ibrl_soft 300 萬步 eval 成功率全程 0，Q→0，teacher_fraction≈0.50（q_gap≈0 → 50/50 擲幣）；bc50/s1-ibrl_soft 到 150 萬步同樣 0。
  對照 bc25 IBRL 30 萬步即開始有成功。bc50 JSRL s0 課表在 40 萬步內把前綴縮到 0（學生 eval 仍 0），最終 0.70；s1 到 125 萬步仍 0。
- 檢查：(1) 兩個老師檔案格式相同（bc_ibrl, 48→4, 3×1024），bc25 載入後 IBRL 正常，故不是載入 bug。
  (2) 老師在 200 示範狀態上：bc25 MSE 0.046、|a| 接近示範；bc50 MSE 0.109、xyz 動作幅度約 2 倍（bc_step 140k vs 19k，較過擬合/決斷）。
  (3) GPU 被兩個 trainer 佔滿，無法同時在環境裡評老師；CPU sim backend 在本機 core dump。已排程 runs/exp5/after_phase0_teacher_eval.sh 在 PHASE0v3 DONE 後評 bc25/bc50（H=50, 512 eps）。
- 暫定判讀：若老師評測 ≈ 隊友的 0.467，則 bc50 IBRL 的 0 是方法本身的真實失敗（每步 50/50 混合強老師與雜訊學生，從未成功 → 稀疏獎勵無訊號 → Q 塌縮）；這會是 IBRL 的真實弱點，也是新方法的切入點。若老師評測遠低於 0.467，bc50 組作廢重跑並回報。

## [Phase 0 v3 結束 2026-12-15 02:20] 隊友的 BC 老師在本機 ≈ 0% → IBRL/JSRL arm 作廢（RLPD 有效）
- Phase 0 v3 18 run 於 01:31 全部跑完（rc=0）。bc25 組：RLPD 0.958±0.034、IBRL 0.895±0.049、JSRL 0.813±0.121。bc50 組：RLPD 0.946、IBRL 3 seeds 全程 0、JSRL 0.70/0/0。
- 老師評測（本機 GPU, 同一個 evaluate_policy, seed 90000, 512 eps, H=50）：bc25 = 0.004、bc50 = 0.002（隊友在 server 上量到 0.219 / 0.467）。
- 根因：兩位老師是在「從 h5 錄製的 env_states 還原出的 obs」上訓練（隊友版 maniskill_demos.py，9897 rows）。本機用隊友版轉出的 state-based demos 上，老師 R²=0.92–0.98（擬合正常）；但這份錄製資料在本機一步重播的 obs 誤差 mean 0.25 / max 3.07，我的動作重播版也丟掉 136/336 條失敗重播 → 本機模擬器（RTX 5070, torch 2.15/cu132, mani_skill 3.0.1）物理與產生 demo 的 server 不一致，錄製狀態分佈不是本機可到達的狀態，老師閉環立即偏離。
  對照：我的動作重播 demos（runs/demos/stackcube_rl_demos200.pt, 9917 rows，本機 success_at_end 1.0）上 bc50 的 x/z R² 為負，bc25 僅 0.7。
- 判定：v3 中所有用老師的 arm（IBRL、JSRL，bc25 與 bc50 共 12 run）等同於「老師 ≈ 隨機」，不能代表 25%/50% 老師，作廢。RLPD（不用老師，用本機重播 demos）6 run 有效。bc25-IBRL 仍達 0.895 是 RL 自己學會的，不是老師帶的。
- 準備動作（不改 protocol，不寫 teachers/）：runs/exp5/teachers_local_prep.sh 以隊友 recipe（bc_teacher.py + pick_bc_teacher.py --no-write）在本機 demos 上重訓 BC 並篩 25%/50% 快照，結果在 runs/exp5/teachers_local/stackcube/{screen,confirm}.json。
- 待使用者決定：是否改用本機重訓的 bc25/bc50 老師重跑 IBRL/JSRL（12 run，約 4 小時）。

## [根因確認 2026-12-15] 老師 0% 的原因是 ManiSkill 版本差異（3.0.1 vs 3.0.0b21），不是硬體
- 隊友 server 環境：`scripts/setup_maniskill.sh` → mani_skill **3.0.0b21**、torch 2.5.1+cu124、gymnasium 0.29.1、pytorch_kinematics 0.7.5。本機 conda `rpd`：mani_skill **3.0.1**、torch 2.15+cu132、gymnasium 1.4、pytorch_kinematics 0.7.6。
- 差異位置：`PDEEPosController.set_action`。b21 用 3 列（僅位置）Jacobian 的 pseudo-inverse 解 Δq；3.0.1 把動作補成 6 維（旋轉差=0）再用 Levenberg-Marquardt 解 6 維 IK，會額外鎖住手腕方向。結果：同樣的動作，TCP 位移幾乎相同（誤差 1e-3 m）但關節解不同（第 7 關節 b21 全程不動、3.0.1 每步移動），5 步內關節角差 0.3 rad，之後抓取/堆疊失敗。
- 排除項：GPU 與 CPU 模擬器重播結果相同（非 PhysX/顯卡問題）；ManiSkillVectorEnv wrapper 與 base.step 到第 49 步前完全一致（之前看到的末步跳動是 auto-reset）；IK solver 參數（LM vs pinv、alpha）對 6 維解無影響；老師檔格式與載入正常。
- 驗證（本機、monkeypatch `Kinematics.compute_ik` 為 b21 位置-only pinv）：
  - 官方示範重播：3.0.1 IK 13/24 成功、關節誤差 0.31 rad；b21 IK **23/24 成功、關節誤差 0.0003 rad**。
  - 老師評測（512 eps, seed 90000, H=50）：bc25 **0.2285**（隊友 0.219）、bc50 **0.4609**（隊友 0.467）。
- 結論：Phase 0 v3 全部 18 run 都是在與隊友不同的環境動力學下跑的（RLPD 的 0.96 也是 3.0.1 動力學下的數字）。要與隊友可比，必須在 b21 動力學下重跑全部 18 run。
- 兩條路：(A) 本機新建 conda env（torch 2.15 cu132 + mani_skill 3.0.0b21，需 numpy<2、gymnasium 0.29.1、pytorch_kinematics 0.7.5），約 6 小時重跑；(B) 租 H100/4090 機器直接用隊友的 setup_maniskill.sh（torch 2.5.1 cu124，不可用 Blackwell 卡），約 2 小時重跑。不建議 monkeypatch 3.0.1，因為其他未知差異可能仍在。
