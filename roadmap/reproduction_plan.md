# SPReD FetchPush 五方法重現計畫

2026-12-04後續變更：使用者要求自行實測32環境平行採樣。目前`configs/fetchpush.yaml`已切至獨立候選`s3-parallel32-v1`、`environment.num_envs: 32`；歷史S0–S3驗收與下列論文重現計畫仍屬原單環境版本，不以新候選回填。單環境SPS與程式已封存，未啟動GPU benchmark或S4。平行版的新root命令、更新預算與HER／checkpoint差異見[parallel32.md](repro/parallel32.md)。

日期：2026-12-03，更新：2026-12-04（Asia/Taipei）。**目前S0重新驗收PASS、S1重新驗收PASS_WITH_DISCLOSED_ASSUMPTIONS、S2及S3工程驗收PASS；S4–S5尚未執行。** 已建立`.env`及uv獨立Python3.8.20環境；五方法、Bash／YAML入口、W&B online、evaluation、影片、完整checkpoint／resume均已實作。S3完成五方法20k短跑、五方法10k＋10k恢復對照與五方法200k pilot，不是正式性能結果；原作者tracked檔案保留。`my_plan.md`是需求文件，不覆寫；本次checkout未找到此檔。


### S0實際交付（已完成）

- 詳細驗收：[S0 report](artifacts/s0/report.md)、[環境manifest](repro/env-manifest.json)、[操作README](repro/README.md)。
- 環境：uv／CPython3.8.20、torch2.2.2+cu121；作者五個精確套件pins全部保留，未使用的TensorFlow排除原因另記。NCCL鏡像wheel hash不同時已拒絕，維持原PyPI wheel與hash。
- 硬體／環境：只有實體GPU1可供CUDA使用，EGL persistent UUID也直接核對同張卡；FetchPush-v2兩集各50步、reward／success／bootstrap語義及102-frame H.264影片通過。
- W&B：[S0環境診斷run](https://wandb.ai/kevinboyulien-national-taiwan-university/spred-fetchpush/runs/kald6o7y)，遠端summary／history／影片讀回通過。此為environment-check，不計入25個正式training runs。
- 兩次smoke共202個診斷environment interactions，RL training interactions=0；首次讀回遇到索引延遲，兩次run及incident皆保留。
- 原始27個tracked檔案／HEAD及三個既有Conda環境metadata指紋不變。S0當時四個缺失baseline留待S2（現在已補齊候選）；S0 PASS不是性能重現PASS。
- 已可執行：`bash scripts/setup_s0.sh`、`bash scripts/check_s0.sh --wandb-online`。這是S0當時的狀態；S1 task YAML及S2訓練入口現在已建立，最新交付見下。

### S1實際交付（已完成，PASS_WITH_DISCLOSED_ASSUMPTIONS）

- [S1驗收報告](artifacts/s1/report.md)、[唯一FetchPush YAML](configs/fetchpush.yaml)、[S1 manifest](repro/s1-manifest.json)。五方法候選參數已可解析，448個設定leaf都有來源／假設分類；尚未正式凍結；缺失baseline已於S2實作候選，作者原比較配置仍有未知。
- [protocol.yaml](repro/protocol.yaml)只有來源、衝突與selected_ref；[來源對照](repro/sources.md)、[8類忠實性缺口](repro/fidelity-gaps.md)、[五方法對照表](artifacts/s1/settings-comparison.md)及18個官方Git blob驗證結果已交付。
- [data manifest](repro/data-manifest.json)：Main hash不變、5000筆、100個推定50步episode、末步成功20%；鎖定環境以next achieved goal重算原reward零差異。假設final-goal relabel的診斷有67筆current／next差異，未對demo新增HER。
- [eval bank](repro/eval-bank.json)：正式0–4 seeds各25個reset指紋，6250個zero-action診斷steps驗證step RNG不變，未評估候選policy性能。
- [W&B S1 protocol-audit](https://wandb.ai/kevinboyulien-national-taiwan-university/spred-fetchpush/runs/dkovtmyp)與設定artifact遠端讀回PASS，不計入training runs。S0本輪也已重新驗收，證據在`artifacts/s0/reaccept-20261203/`。
- 已可執行：`bash scripts/check_s1.sh`；需要重建eval bank才加`--refresh-eval-bank`。6個錯誤設定拒絕檢查通過，TD3 resolved config不含demo資料／statistics；S2已驗證實際TD3 loader完全不開demo檔、normalizer初始count=0。
- 採公開main起點；Q-filter、AWAC-r、RLPD及TD3原比較缺失部分有明確候選與理由，但未解的作者原設定仍是未知。S1通過不是完整忠實性或性能PASS。
- S0／S1階段training interactions皆為0；本輪開始S2前的重新驗收證據保留於`artifacts/s1/reaccept-before-s2/`。S2互動另列，不回填成S1或正式結果。

### S2實際交付（工程PASS，性能尚未驗收）

- [S2驗收報告](artifacts/s2/report.md)、[S2 manifest](repro/s2-manifest.json)、[實作／修改分類](repro/s2-implementation.md)。S1候選YAML未按任何interface分數調參，hash維持不變。
- 五方法：SPReD-E沿用作者網路及可對照更新；TD3官方更新移植／無demos；Q-filter依論文重建point Q1；AWAC-r官方weighted Gaussian logprob移植／零pretrain／持續resample；RLPD原法PyTorch移植／10獨立LayerNorm critics／50:50／G20:1。後四者並非SPReD作者未公開的baseline原碼。
- 11組必要語義測試通過；SPReD-E兩critic／一actor更新與作者參數差異0；Q1 actor／point filter不受Q2變動影響；空mask／零IQR／overflow／HER／bootstrap／TD3資料隔離／RNG與optimizer恢復通過。
- 五方法各1,000 steps的Bash→YAML→W&B→eval→checkpoint／影片鏈路通過；每run有25集最終eval。這個budget下只有AWAC-r有一次真實更新，其餘方法仍warmup，故另以直接更新測試驗證梯度，不稱已學會FetchPush。
- AWAC-r連續1,000與500＋500受控恢復：模型、targets、optimizer、replay、normalizer、RNG及MuJoCo狀態完全一致，接回同一W&B id，沒有重複metrics。
- W&B online、summary／history／artifact遠端讀回通過；完整replay checkpoint存在本機，雲端artifact保存檔案索引與hash。Ctrl+C／SIGTERM會等完整episode後保存；SIGKILL／crash後不靜默回退，需保留失敗attempt另記重跑。
- 重新驗收中所有早期run／日誌保留，不刪除較低success結果。S2驗收當時S3與正式25 runs均未啟動；目前S3已完成，見下。S2 PASS只表示工程可進S3，原作者配置未知與paper/code衝突仍存在。

### S3實際交付（已完成，工程PASS；非性能重現）

- [S3驗收報告](artifacts/s3/report.md)、[S3 manifest](repro/s3-manifest.json)、[raw pilot圖](artifacts/s3/figures/pilot-raw.png)、[成本估計](artifacts/s3/budget.json)、[W&B彙整run](https://wandb.ai/kevinboyulien-national-taiwan-university/spred-fetchpush/runs/wfm3zcov)。
- 12項preflight語義測試PASS；五方法各20k／seed1000，另五方法10k＋10k恢復後，模型／optimizer／normalizer／replay／RNG／環境狀態與主短跑完全一致。五方法各200k／獨立seed1001也完成，15個accepted runs與W&B遠端summary／history／artifact讀回皆PASS。
- 終端獨立timer每10秒顯示真實train step、最近視窗SPS、平均SPS、phase、loss及最近eval；不等episode結束才印、不消耗training RNG。各run保留raw heartbeat與固定eval影片。
- 200k單seed success：SPReD-E 0.04、AWAC-r 0.40、Q-filter 0.08、TD3 0.08、RLPD 0.96。這些不是Table1的1M／5seed結果；AWAC critic估值偏移與SPReD-E低demo weights列為診斷，沒有因分數調參。
- RLPD pilot約145.1k遭遇非正常中斷（exit143、來源未確認），原attempt及W&B保留，從140k完整checkpoint另建顯式非正式fork接60k。驗收軌跡1.2M train／300k eval；含中斷分支的實際互動為1,205,128–1,205,150 train及301,250 eval。重疊102筆／2758個train、eval純量完全一致，但不能掩蓋額外物理互動。詳`artifacts/s3/recovery-lineage.json`。
- 後段觀察SPS約275／64／279／279／8，僅實體GPU1循序跑正式25 runs估計約209小時（觀察範圍203–217小時，非保證或信賴區間）。1M-row replay儲存／讀回digest一致，serialized約480MB。效能試驗均未採用，算法runtime與候選配置不變。
- 原27 tracked檔案／HEAD與3個舊Conda環境metadata仍一致。可供正式設定凍結審查，但baseline作者配置與paper/code差異仍未解，不自動進S4。

## 1. 可行性與目前狀態

可以著手重現「Fetch 機械臂推方塊到目標」的 **FetchPush**。這不包含 HandManipulateBlock 的方塊旋轉、FetchStack 堆疊或真實機器人。程式量小的原因是環境由 MuJoCo／Gymnasium Robotics 提供，核心更新集中在一個 agent；不代表 Table 1 的所有 baseline 或實驗管理都已提供。S2現在具備五方法可執行候選，**尚未完成五seed正式比較或性能重現**。

正式範圍固定為 SPReD-E、AWAC-r、Q-filter、TD3、RLPD，各 5 個 training seeds、每 run 1,000,000 次真實 training environment interactions，共 25 runs／25M interactions。使用固定 demonstrations 加 online RL；不查詢 teacher、不新增 temperature 方法、不改成 PPO／一般 SAC 比較、不擴充任務。RLPD 本身若沿用官方的 stochastic actor／entropy 元件，屬原算法必要內容，不算新增第六種 SAC 方法；但不能據此任意把 SPReD 或其他方法換成 SAC。

### 本地與上游來源（已查證）

- 本地：`/home/kevinlien/Q_temperture`，`origin=https://github.com/kevin-lien/Q_temperture`，分支 `main`，初始 `git status --short` 無輸出。
- HEAD：`4a94e99da64523da66c07fa73355ab2bfb31b301`。作者 `YujieZhu7/SPReD` 的公開 `main` 也是此 commit；已查 recursive tree、branches、notebook 備份及 `git ls-remote --heads --tags`，只見 `main`，沒有其他公開 heads／tags。不是僅憑 README 判斷。
- 核心檔：`SPReD.py` 284 行、`Standard_test.py` 233 行、`Stacking_test.py` 235 行。Python AST與核心agent runtime import已通過；S2已另外做更新一致性與梯度測試。`Standard_test.py` 是完整訓練及評估入口，import 也會執行頂層程式，不應當作單元測試 import。
- `.ipynb_checkpoints/SPReD-checkpoint.py` 與核心 agent 相同；入口備份有不同 `lambda1` 和 done 寫法，沒有補齊 baseline，不能當成較新權威版本。已進一步查正式 supplementary ZIP：也只有同五種ensemble方法，沒有另外四個目標baseline；其入口恰與本地notebook入口備份相同，來源衝突如下。

以下表格記錄**未加repro模組的作者checkout**；S2補齊後的當前狀態見上方S2交付與`repro/s2-implementation.md`。

| 目標方法 | 原始checkout狀態 | 來源分類與最小補齊方案 |
| --- | --- | --- |
| SPReD-E | 已有，方法字串 `SPReDE`，10 critics 預設 | **作者原碼**；保留更新及權重梯度語義，加入必要工程與顯式數值防護 |
| TD3 | 沒有無 demonstrations 的完整路徑；現有 `train()` 無條件抽 demos | **移植** `sfujim/TD3` 的 twin critic、Q1 actor objective，再接 FetchPush／HER 介面；不能將 ensemble 平均 actor 當標準 TD3 |
| Q-filter | 只有 `EnsQfilter`，使用 ensemble mean | **依論文重建** SPReD §3 的點估計 Q-filter；用 TD3 twin critic、Q1 filter／actor 作暫定解釋，原比較實際細節仍屬**未知**；不能只把 EnsQfilter 改名稱 |
| AWAC-r | 未見 AWAC actor、log probability、resampling 實作 | **移植** AWAC 官方 RLKit 更新，再**依論文重建**「零 pretraining、持續抽 demos」；FetchPush 專用比例及超參數仍有**未知** |
| RLPD | 沒有 LayerNorm 或 RLPD 更新路徑 | **移植** `ikostrikov/rlpd`，保留 ensemble、LayerNorm、symmetric sampling 和其更新排程；SPReD 採用的 FetchPush 配置仍有**未知** |

其他現有分支 `SPReDP`、`Nonpara_pairwise`、`Nonpara_cross` 不納入正式五方法。任意傳入 `--method TD3/AWAC/RLPD` 不會得到該算法，actor 更新可能因 `BC_loss` 未定義失敗。

### 本機能力（最初只讀盤點；最新驗收見S0 manifest）

Ubuntu 24.04.4、Linux 6.8；兩張 NVIDIA GeForce RTX 4070 Ti，各 12,282 MiB，driver 580.173.02。當前 base Python 3.14.10；metadata 顯示 NumPy 2.5.5、Gymnasium 1.4.0、W&B 0.31.2，沒有 torch、MuJoCo、Gymnasium Robotics。可見既有 conda 環境 `rpd`、`rpd_octo`；本輪未更動，也未假設它們就是 AEG。後續S0已完成CUDA、headless rendering、GPU與磁碟／RAM驗收，詳見manifest。不可把 driver 支援能力當成 PyTorch CUDA runtime 版本。

### Main demonstrations（已實際讀取）

`Demonstrations/Main/FetchPush-v2.pkl`：1,593,049 bytes，SHA-256：

```text
ee5639bfd22a6530684f11dfc73dfc60539ec98fe7f0773fe81895da89deb15e
```

受限反序列化檢查結果：list，共 5,000 筆 tuple，每筆六欄 `(state, action, reward, next_state, desired_goal, terminal)`；shape 依序 `(25,), (4,), scalar, (25,), (3,), scalar`。state／action／goal 為 float64，reward 為 float32，最後欄為 bool；全部數值有限、action 在 [-1,1]、terminal 全 False。依 state continuity 與 goal continuity 可分出 100 段，每段 50 步；**這是從內容推定 episode 邊界，檔案本身沒有 episode_id／truncated 欄**。

reward 有 4,298 筆 -1、702 筆 0；100 段末步有 20 筆 reward=0，得 0.20，不能用 702/5000 當 episode success rate。以 `next_state[3:6]` 和 goal 距離 0.05 重算 reward，全數相符；用 `state[3:6]` 會有 33 筆不同。S0已確認該段observation為object position，S1亦以locked env的`is_success`規則驗算20/100成功。

Main 與 `DemoQuality/FetchPush-v2_poor.pkl` 位元完全相同，是已查證事實，**不是選錯 Main**；符合 Appendix E 的 FetchPush 低品質示範。仍以 Main 路徑與上述 hash 鎖定，不換 expert／suboptimal 資料。對照 hash：expert=`a699026332a27aa7e1acfaae58a5b5d2f2435f5cddea73dff9e5576cfe97410b`；suboptimal=`c5b76184048d75d88a2058f91a321fb594af0d49c86eb4f58787d3ce714456d1`。AWAC 若用 bounded distribution，注意資料有 24% action 分量恰在 ±1，log probability 的邊界處理必須依移植 policy 定義，不能讓 inverse tanh 產生 inf 或悄悄改資料。

## 2. 證據、設定表與未決事項

以下區分 **已查證 code／paper／data**、**重現者暫定決策**、**未知**；暫定值不是作者已公布配置。S1已產生唯一`configs/fetchpush.yaml`與來源稽核用`protocol.yaml`；完整lock與驗收證據均已交付，S2實作與工程驗收已完成，最新限制見`repro/s2-implementation.md`。

### 來源索引

1. [SPReD arXiv v1 全文與附錄](https://arxiv.org/html/2509.15981v1)：已讀 §3–6、Table 1、Figure 1、Appendix C/D/E；§5 的理論性質不直接解決程式中權重是否 detach 的問題。
2. [NeurIPS 正式頁](https://proceedings.nips.cc/paper_files/paper/2025/hash/7554259f1a08e2c679398722669c63c7-Abstract-Conference.html) 與 [正式 PDF（含附錄）](https://proceedings.nips.cc/paper_files/paper/2025/file/7554259f1a08e2c679398722669c63c7-Paper-Conference.pdf)：已核對目標 Table 1、Appendix C/D/E。正式 PDF SHA-256=`7646a3255722787d572c8f8211d893a30c4ffe7d9a978646cffe8bc323d5ae0d`。亦已下載並檢查[正式 supplementary ZIP](https://proceedings.nips.cc/paper_files/paper/2025/file/7554259f1a08e2c679398722669c63c7-Supplemental-Conference.zip)，其額外來源差異見下。
3. [作者固定 commit](https://github.com/YujieZhu7/SPReD/tree/4a94e99da64523da66c07fa73355ab2bfb31b301)；程式行號以下均以此 checkout 為準。
4. [Robotics v1.2.4 registry](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.2.4/gymnasium_robotics/__init__.py)、[Fetch reward](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.2.4/gymnasium_robotics/envs/fetch/fetch_env.py)、[robot step](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.2.4/gymnasium_robotics/envs/robot_env.py)：確認 FetchPush-v2 為原生 mujoco backend、50 步 TimeLimit，reward 使用執行 action 後的 achieved goal。不要依最新版 v4 文件把環境升版。
5. [TD3 官方碼](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py)：twin critics、target min、actor Q1、delayed update。預設 LR／discount 是原 TD3 的值，不直接當成 SPReD 比較配置。
6. [Q-filter 原論文](https://arxiv.org/pdf/1709.10089)，§IV Eq.6–8：原方法為 DDPG＋HER，BC 寫成樣本平方距離總和，含另一個 demonstration resets 變體。作者[專案頁](https://ashvin.me/demoddpg-website/)未找到官方實作連結；搜尋到的第三方程式不標成作者原碼。本次依 SPReD 的 TD3 比較描述重建，不擅自加入 demonstration resets、原論文其他任務超參數或額外 regularization。
7. [AWAC 原文](https://arxiv.org/pdf/2006.09359)、[作者網站](https://awacrl.github.io/)、其連結的 [RLKit](https://github.com/rail-berkeley/rlkit/tree/ac45a9db24b89d97369bef302487273bcc3e3d84/examples/awac)、[trainer](https://github.com/rail-berkeley/rlkit/blob/ac45a9db24b89d97369bef302487273bcc3e3d84/rlkit/torch/sac/awac_trainer.py)：已核對 weighted log-likelihood、detached advantage weights；範例含 pretraining，不能原封不動稱 AWAC-r。
8. [RLPD 原文](https://proceedings.mlr.press/v202/ball23a/ball23a.pdf) §4、Algorithm 1、Appendix B.2，及[官方固定 commit](https://github.com/ikostrikov/rlpd/tree/c90fd4baf28c9c9ef40a81460a2e395092844f88)：已核對 `configs/rlpd_config.py`、`configs/sac_config.py`、`train_finetuning.py`、`rlpd/agents/sac/sac_learner.py`。官方 JAX 與本 repo PyTorch 不同；優先少量移植並驗證更新語義，不引入整套 D4RL／Adroit 任務。

**正式supplementary來源衝突（已實際比對）**：ZIP SHA-256=`26be10f0ace9d50e3b309c95a99968046c909022c2b7466d6d926d17ad22800c`，內有`Code/`及同組demonstrations，無額外baseline。`Code/SPReD.py`、requirements與Main FetchPush資料和本地位元相同；`Code/Standard_test.py`則不同（SHA-256=`f86e9c0f4df06a77203cea75f7e4d6ec2278da7df9ca0119b1a98878fe7cc964`）：

| 設定 | GitHub main／本地入口 | 正式supplement入口 | 影響／暫定選擇 |
| --- | --- | --- | --- |
| lambda1 | 0.001，與paper Appendix C一致 | 0.01 | actor的RL／BC權重相差10倍；暫用main＋paper一致的0.001，不能聲稱所有作者來源一致 |
| episode end | loop只看truncated | terminated OR truncated | 固定FetchPush-v2 underlying不terminated，預期episode邊界相同；用smoke驗證 |
| online replay terminal欄 | terminated | terminated OR truncated | supplement在第50步關閉online bootstrap；main則仍bootstrap；會改target，須視為實質protocol差異 |
| HER replay terminal欄 | `compute_terminated` | `compute_terminated OR compute_truncated` | unwrapped FetchPush兩者False，supplement的HER rows仍bootstrap；因此其online／HER最後步處理還不對稱 |

本輪未確認Table 1實驗究竟使用哪一版入口。S1選定main作可追溯起點的理由是本地checkout＋paper的lambda1相符；這不是已證實的Table 1執行版本，必須在最終忠實性結論揭露。S0已封存並hash驗證正式PDF／ZIP與相對main的diff；S1沿用此固定來源，不依賴只存在`/tmp`的檔案。

### 已知核心配置（非所有 baseline 的共同預設）

本表以本地碼可驗證的配置為主；與 [Appendix C/D/E](https://proceedings.nips.cc/paper_files/paper/2025/file/7554259f1a08e2c679398722669c63c7-Paper-Conference.pdf) 交叉核對，衝突逐項揭露。

| 項目 | SPReD-E 已知值／證據 | S1／S2 應固定的口徑 |
| --- | --- | --- |
| 環境版本 | requirements：mujoco 2.3.7、gymnasium 0.29.1、robotics 1.2.4；README Python 3.8 | FetchPush-v2、原生 mujoco；runtime相容性已在S0驗證，不換v3/v4 |
| Reward／成功 | sparse -1/0；Robotics threshold 0.05m | reward 是 `-(distance > threshold)`，is_success 是 `distance < threshold`；邊界不能自行用 reward==0 替代成功定義 |
| Horizon／輸入 | registry 50；state25＋goal3、action4 | episode 不因首次成功結束；policy 輸入28維，[-1,1] action |
| HER | `Standard_test.py:157–173`，每筆原 transition 加一筆 episode-final goal relabel | final strategy、1:1 original/HER、非 future-k=4；原碼 reward 時序疑點見下 |
| Demo | Main、5000 transitions、100×50、末步成功20% | 四個 demo 方法固定此檔；TD3 不開檔、不用其 statistics |
| Normalization | `SPReD.py:15–21`、入口23–39、99–105、128–144、162–163 | Welford population variance M2/count；輸入先clip ±200、除std+1e-6、再clip ±5；demo方法由demo初始化，原碼還把HER輸入加入統計；eval不更新 |
| Network／critic | `SPReD.py:23–98`，兩層256 ReLU、deterministic tanh actor、10獨立vectorised critics | ensemble不是10個訓練seeds；TD3／Q-filter保留twin critics，AWAC／RLPD另列，不統一成10 |
| Critic objective | `SPReD.py:160–187`：online MSE mean＋demo MSE mean | 1024 online、128 demo分開平均後相加；不是合併1152筆平均，兩來源實際loss權重相等 |
| Actor objective | `SPReD.py:189–277`搭配main入口：`-0.001*mean(Q_ensemble)+1/128*BC`；supplement入口lambda1為0.01 | deterministic policy gradient只用online states；BC先平均action4維，再對demo batch平均，保留此尺度；來源差異明列 |
| SPReD-E weight | `SPReD.py:229–245`：A為demo／policy ensemble mean差；beta=10×兩個IQR平均；clip(exp(A/beta)-1,0,1) | alpha=10；quantile沿critic軸；原碼**未detach**，須保留／記錄，不套用AWAC的detach習慣 |
| Optimizer | Adam、LR=1e-3；batch1024／128、gamma0.98、capacity1e6 | capacity含HER rows、demo另存；不要只記batch比例而忽略loss reduction |
| Exploration／target noise | 入口137–139：actor＋N(0,0.1)，最後clip action；target sigma0.2、clip0.5 | warmup仍使用未訓練actor＋noise，沒有官方TD3式隨機action warmup；CLI的noise／freq目前被118行硬編碼忽略 |
| Warmup | 入口175行：`len(replay_buffer)>10240` | 這是含HER的rows，不是10240真實互動；固定50步時首次更新在5150 training steps；不能默默改成10240 env steps |
| UTD／actor頻率 | 每episode後`train(iterations=2)`，每2次critic optimizer step做1次actor／targets更新 | 50步episode ⇒ warmup後critic UTD約0.04、actor約0.02；不是每env step更新2次，更不是UTD20 |
| Target update | code tau0.005（入口63／agent89）；paper Appendix C為0.001 | 明確衝突；暫以公開code 0.005為可追溯起點，S1確定後寫決策，不依成績挑值 |
| Evaluation | 入口182–215：每100 episodes、25 test episodes、無noise、最後一步info.is_success | 50步時每5000 training steps；eval seed=training seed+100，另有一次被丟棄的seeded reset，見下 |
| 訓練長度 | 入口default4M，Table 1 FetchPush指定1M | 正式必須顯式設1M；不能照default跑完再報最好checkpoint |
| Seeds／SD | code只有default training seed=1；未找到5個作者seed列表／統計腳本 | 暫定正式0–4、SD主報ddof=1另附ddof=0；都標「重現者選擇」 |

### baseline 配置不可合併抹平

| 項目 | TD3 | Q-filter | AWAC-r | RLPD |
| --- | --- | --- | --- | --- |
| Policy／actor loss | deterministic、`-Q1(s,pi)` | TD3 actor＋點估計filter BC | stochastic policy、`-E[w_detached*log pi(a_data|s)]`；不是SPReD-E的MSE | 官方stochastic actor／entropy objective＋ensemble mean Q；不加BC |
| Critics | 2，target min2、actor Q1 | 暫定2，filter用Q1；作者本次比較細節未公布 | 官方twin Q；Q／V取法、policy family和log_std範圍逐項移植鎖定 | 10、LayerNorm、target subset；不能只在TD3掛demos |
| Demo資料流 | 完全不用，包括normalizer | 持續抽獨立demo buffer | **沒有pretraining**，actor／critic的每次更新持續抽demo與online；不是只在初始buffer放一次而隨online稀釋 | 對稱抽online／offline，1:1；HER rows屬online buffer |
| Batch／loss尺度 | 暫按SPReD任務protocol的online1024；LR／gamma／schedule與原比較一致性待S1 | 暫按1024＋128；full-batch mean與accepted-only mean衝突須明列 | 比例、batch、AWAC beta、權重正規化／截斷、LR、gamma、UTD：**SPReD FetchPush配置未知** | 原RLPD Appendix B.2：128online＋128offline、LR3e-4、gamma0.99、tau0.005、UTD20；**不是已查證的SPReD FetchPush配置** |
| 更新細節 | twin MSE sum等官方尺度保留 | hard mask不可空mean；嚴格`>`或`>=`要鎖定 | 原文exponential advantage；官方trainer有softmax／exp等模式，例子beta也不同；必須選定來源配置，weights detach，zero actor／critic pretrain | 官方每批做G次critic更新、每critic步更新targets，再做1次actor及entropy更新；不是G次全部網路更新 |
| 仍待確認 | 原比較是否沿用共用episode schedule、tau及loss係數 | DDPG原文與SPReD TD3版本、critic選擇、BC分母 | resample比例、entropy是否關閉、V估計、action取樣／評估規則 | FetchPush用2或3層、CDQ subset、entropy backup、warmup action、UTD及input normalization |

RLPD 官方 training flag 的 UTD default=1，但官方 state-based README 命令及 Appendix B.2 使用20，不能只讀flag default；官方 locomotion／AntMaze／Adroit 的depth和entropy backup還不同。AWAC官方example有50k Q pretraining，不能照抄。沒有找到SPReD的特定配置前，S1應建立單一、有依據的暫定移植配置並標`assumed`，不以pilot分數搜尋配置。涉及原比較身分的未知若保留，最終最多聲稱「公開碼／原法重建下的部分重現」。

### 靜態 code review：須在正式跑前處理

| 優先級／位置 | 已看到的問題與影響 | 處置類別與驗證 |
| --- | --- | --- |
| P0 `SPReD.py:145–158,199–274` | 只支援列出的ensemble方法；未提供四個目標baseline | 算法移植／重建；五方法各做識別與更新測試，拒絕未知method |
| P0 `Standard_test.py:157–171` | HER transition `(s,a,r,s')` 的reward卻用**s**的achieved_goal；官方環境step使用**s'** | paper／code／環境語義差異；以跨越threshold的例子驗證，不能當成單純數值修補 |
| P0 `SPReD.py:234–238` | IQR=0可能0/0；先exp再clip不能阻止overflow／非有限梯度 | 數值防護；保留正常區域函數與梯度，beta=0單獨定義並計數；不可偷偷detach |
| P1 `SPReD.py:204–205` | accepted-only MSE：空mask會NaN；分母是accepted_count×action_dim，與full demo batch expectation不同；且`>=`與paper嚴格`>`不同 | 空mask回0屬必要數值處置；分母／不等號屬算法決策，不能混在同一「bugfix」裡 |
| P1 `SPReD.py:210–242` | hard／soft BC尺度不同；SPReD weights有梯度；std分母也未保護 | SPReD-E主路徑保留作者reduction和weight梯度；SPReDP不屬本次五方法，不為此擴大實作範圍，但記錄疑點 |
| P1 入口140／202、145 | `done`接的是truncated，loop忽略terminated；replay bootstrap存terminated | episode end應為terminated OR truncated、bootstrap只因terminated關閉；FetchPush-v2 underlying兩者False，TimeLimit在50步truncated，因此這項loop修補預期不改其資料，仍測試證明；不能把兩者OR後當bootstrap mask |
| P1 入口175–179／63 | HER rows warmup、episode-based更新及tau差異 | 實驗protocol差異，不「修正」成慣用UTD1／20；保存真實optimizer counters驗算 |
| P1 入口226–233 | 只在最後np.save、未mkdir Results；沒有model／optimizer／replay／resume | 工程；先建目錄、逐次append logs、atomic checkpoint，避免跑完才因路徑不存在失敗 |
| P2 入口118／CLI | CLI policy_noise、noise_clip、policy_freq沒有實際傳入；部分參數沒有type | 工程；resolved config與agent值一致，未知參數直接拒絕 |
| P2 replay `list.pop(0)` | 大buffer時O(N)搬移，CPU吞吐可能劣化 | 先量測；必要才用環形儲存，保留抽樣without replacement與順序語義，任何RNG draw改變列入工程差異 |

**暫定決策原則**：先保留一份可讀的原始code reference，新增runner不覆蓋原入口。`protocol.yaml` 每個爭議有`paper_value/code_value/selected_value/source/status/reason`。預設以公開碼可追溯行為為起點：tau0.005、episode兩次critic、HER-row warmup、SPReD-E未detach、原BC尺度；HER reward先清楚記為`legacy_current_achieved_goal`。S1在鎖定環境驗證後，若改用`next_achieved_goal`，必須命名新protocol版本並標**語義修正**，不再稱未修改作者設定。本次只凍結一個正式profile，不能把不同修補版本各跑後挑最接近論文者；不額外展開controlled ablations。

最可能阻礙忠實重現的三項問題：

1. **baseline原比較配置缺失**：四個目標方法本地缺碼，AWAC-r／RLPD FetchPush設定未完整公開；即使移植正確，仍可能無法證明與Table 1相同。
2. **訓練與loss語義及來源衝突**：正式supplement／main的lambda1與TimeLimit bootstrap不同，再加episode-based UTD、HER-row warmup、HER reward時序、BC reduction、weight梯度及tau，足以改變整條曲線，不能只匹配network／LR。
3. **環境與評估口徑未完全鎖定**：當前Python不符作者依賴；需v2 runtime和render實測；作者training seeds、ddof與baseline evaluation action rule未知，25 episodes本身也有明顯評估噪聲。

## 3. 階段依賴與共用規範

依序為 **S0 → S1 → S2 → S3短跑 → S3 pilot → 凍結 → S4 → S5**。S0／S1未通過不開始長跑；S2可先做與未知無關的logging／計數工程。後續使用者指定某階段後，該階段必要的讀取、建立檔案、環境修補及驗收自行完成，不為每個小操作重複詢問；超出階段的正式25 runs不提前啟動。

### 使用者指定的執行規則（本輪更新，優先於較早預設）

- **GPU只用實體1號卡**：本輪以`nvidia-smi`確認UUID=`GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`。`.env`用UUID設定`CUDA_VISIBLE_DEVICES`，程序只會看見這張卡，PyTorch內使用`cuda:0`。只用一個訓練process循序跑methods／seeds，不使用實體GPU0，也不在忙碌時自動換卡。啟動時將實體index／UUID／程序device對應寫入terminal、manifest及W&B。
- **機器設定放`.env`**：repo／demonstrations／輸出／獨立環境路徑、GPU、W&B project／entity及render backend。已建立本機`.env`與可分享的`.env.example`，並將本機檔、環境與輸出加入`.gitignore`。不把W&B API key複製進檔案；使用者已告知login完成，S0／S2只驗證獨立環境可沿用認證與project權限，不要求重複登入，除非實際驗證失敗。
- **訓練超參數只有一個來源**：`configs/fetchpush.yaml`收納FetchPush任務、共用參數、五方法各自參數、seed lists、各stage步數及evaluation。`.env`不放LR／batch／訓練steps；`repro/protocol.yaml`只保留來源、衝突與採用理由，不能再有另一套獨立可修改的訓練值。每run另保存解析後的完整config快照和hash，這是紀錄，不是新的手動設定來源。
- **一支Bash訓練入口**：`scripts/train.sh`讀`.env`及`--config configs/fetchpush.yaml`，支援`--stage interface|short|pilot|formal`、`--method all|sprede|awac_r|qfilter|td3|rlpd`及可選`--seed`。method可用逗號指定子集合。除method／seed／stage／resume等執行選擇外，細部hyperparameters從YAML修改；不在Bash硬編碼。預設`--method all`，但stage必須明確指定，不能無意開始25個正式runs。
- **全程W&B online**：S3短跑／pilot開始就有即時曲線，不等到S5。每個method×seed各一training run，含stage／protocol version／method／seed／config hash；group用共同實驗版本與stage，圖按`method`分組。記錄`eval/success_rate`、loss、SPS、counters、checkpoint與影片索引。使用[W&B自訂橫軸](https://docs.wandb.ai/models/track/log/customize-logging-axes)把曲線綁定`train_env_steps`，不能用API log次數或optimizer steps冒充environment interactions。

**環境工具決策**：優先使用**uv＋專案獨立Python3.8.20環境**。作者README使用Conda，但FetchPush-v2路徑目前未發現Conda專屬依賴。已確認本機uv0.13.6可列出Python3.8.20下載版本；這只證明可取得interpreter，不代表MuJoCo／torch相容性已PASS。uv可管理[獨立Python版本](https://docs.astral.sh/uv/concepts/python-versions/)，本次以`uv pip compile/sync`鎖定及重建作者requirements，不為工具遷移升級算法依賴，也不強求改成完整package專案。若S0發現實際interpreter／native ABI問題且有證據顯示獨立Conda環境可解，才在新prefix試Conda，記錄原因、環境lock與`.env`中的`SPRED_RUNTIME`；不修改舊AEG／rpd環境。單純缺EGL系統library不能直接歸咎uv。

**已實作的使用方式**（S3已驗收，formal仍需設定凍結及相符的驗收來源，現在會拒絕執行）：

```bash
# 正式全部：5 methods × YAML中的5 seeds；僅實體GPU1，循序執行。
bash scripts/train.sh --config configs/fetchpush.yaml --stage formal --method all
# 正式單一方法：跑YAML內該stage的全部seeds。
bash scripts/train.sh --config configs/fetchpush.yaml --stage formal --method sprede
# 指定方法與單一seed。
bash scripts/train.sh --config configs/fetchpush.yaml --stage formal --method awac_r --seed 0
# 短跑及pilot也用同一支入口。
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method all
bash scripts/train.sh --config configs/fetchpush.yaml --stage pilot --method all
```

`train.sh`應`set -euo pipefail`，相對腳本位置找到repo／`.env`，`set -a; source ...; set +a`後切到`SPRED_REPO_ROOT`。在import torch／MuJoCo前設定GPU及render環境變數，再用獨立環境的絕對Python路徑啟動runner；不要求使用者先手動activate。驗證DATA／OUTPUT路徑、method及seed、GPU UUID、W&B online、config完整度；失敗時非零退出並輸出原因，不能`set -x`洩漏環境變數。manifest由這份YAML展開產生，正式凍結後不可再混用更新後的YAML；resume必須核對原config hash並接回原W&B run。

**完整可執行設定**：[configs/fetchpush.yaml](configs/fetchpush.yaml)。不另放省略字段的訓練YAML範本；來源、selected_ref及未知見[protocol.yaml](repro/protocol.yaml)。修改數值超參數後產生新hash；未知／拼錯字段與尚未支援的算法語義會被拒絕，不靜默忽略。

S0–S5的可見成果：S0是可運行環境和隨機policy影片；S1是這份YAML與設定證據；S2是五方法與Bash入口；S3是W&B短跑／pilot曲線；S4是25個正式training runs；S5是**W&B上的FetchPush五方法mean±SD learning curves、1M比較表、raw資料與影片**。

以下檔案結構為目標，S0的`.env`／`.env.example`／`.gitignore`、依賴lock、env checks及setup／check腳本已建立；S1 task YAML、資料／來源manifest與稽核工具亦已建立，S2五方法與train入口已建立；S5統計／報告工具仍為**預計新增**；只保留一套簡單Python runner，不搭建分散式平台：

```text
.env  .env.example  .gitignore
configs/fetchpush.yaml             # 單一任務、五方法、stage與evaluation超參數
scripts/train.sh                  # 唯一使用者訓練入口
scripts/{setup_s0,check_s0}.sh      # S0已實作：環境重建／驗收
repro/
  protocol.yaml                   # 人可讀的來源、衝突與選擇，引用task YAML字段
  # 不建立五份獨立可修改的訓練config；統一使用下方task YAML。
  env.py  data.py  replay.py  normalizer.py  evaluate.py
  agents/{common,deterministic,awac,rlpd}.py  # deterministic含SPReD-E/TD3/Q-filter
  train.py  launch.py  summarize.py  checks.py
repro/test_s2.py
repro/requirements-constraints.txt
repro/requirements-reproduction.in # 引入作者requirements，另列wandb/PyYAML/影片工具
repro/env-manifest.json  repro/requirements.lock.txt
repro/sources.md  repro/deviations.md  repro/data-manifest.json
repro/manifests/{smoke,pilot,formal-v1}.json
repro/README.md
artifacts/{s0,s1,s2,s3,s4,s5}/
```

所有**預計新增**命令要等相應階段完成檔案後才可執行；下文不表示目前可直接跑。低階檢查／報表命令先在repo根目錄`set -a; source .env; set +a`，再執行獨立環境Python；使用者訓練命令統一由`train.sh`自動載入，不需手動activate。下文`artifacts/`是目前`.env`的輸出路徑示例，實作必須以`SPRED_OUTPUT_ROOT`解析，資料以`SPRED_DATA_ROOT`解析。`python -m repro.checks`採子命令（如`env`、`data`、`protocol`、`runs`），不再拆出大量工具。S2實際每個run目錄保存`task-config.yaml`、`resolved-config.json`、來源／依賴hash與W&B id所在的`run.json`、`metrics.jsonl`、`evaluation.jsonl`、`checkpoints/`、可選`evaluation.mp4`、`events.jsonl`及`progress.json`；launcher stdout可重導向log。必要欄位為`train_env_steps/eval_env_steps/replay_rows/her_rows/critic_updates/actor_updates/target_updates/episode/seed/protocol_version`。

## S0：環境與來源鎖定

**目的**：得到可重建且不影響既有AEG／rpd環境的FetchPush-v2環境；證明reset／step／render能運行。本階段現已完成，實際證據以S0交付manifest／report為準；以下保留執行與驗收流程。

**具體工作、模組**：

1. 保存`git status --porcelain=v1`、HEAD、remote、tracked diff與untracked清單，若有使用者修改，不reset／clean／覆蓋。再次查本地`AGENTS.md`；記錄原始檔hash。上游只讀查核或另外存入`/tmp`，不改origin。
2. 依`.env`在`.envs/spred-fetchpush`建立uv獨立環境，Python3.8.20作作者Python3.8基準；uv下載／cache也放專案內。先確認該prefix不存在，存在時檢查用途，不直接覆蓋。若有具體相容性證據才試新Conda prefix，將選定runtime與prefix寫回`.env`；既有環境完全保留。
3. 以現有requirements為輸入、為未鎖定torch／numpy／tensorflow等解析一組Python3.8相容constraints，再安裝。新增`repro/requirements-reproduction.in`引入作者requirements並明列wandb、PyYAML、imageio及MP4 encoder等工程依賴；constraints只限制版本，不會自行安裝套件。現有Cython0.29.21／MuJoCo2.3.7／gym0.26.2／gymnasium0.29.1／robotics1.2.4先保持；不得直接pip升成最新版。CUDA版torch需實測GPU矩陣運算及optimizer step。若TensorFlow等未使用依賴造成衝突，先證明不在FetchPush import路徑，再將其排除或另鎖版本並記理由，保留原requirements。若不得不改Python版本，另建prefix並記偏差，不能謊稱作者環境。
4. `repro/checks.py env`在獨立程序測試：顯式正確註冊Robotics、FetchPush-v2 entry point、reset `(obs,info)`、step五回傳、三個obs keys、25／3／3 shapes、action4／範圍、reward型別及值、50步TimeLimit。核對success不終止episode、bootstrap語義。
5. headless先`MUJOCO_GL=egl`測`render_mode=rgb_array`；取得有限uint8 RGB frames並編出可播放MP4，必要時測OSMesa fallback且記錄backend／系統library。訓練不render，影片用另外eval env。
6. 檢查RAM、磁碟可用空間、實體GPU1使用率；記錄torch build CUDA／cuDNN、driver、GL／ffmpeg版本、uv版本、Python發行版本與平台。產生含hash的套件lock、安裝後freeze、系統manifest與五方法可用性表；只有實際採用Conda fallback才產生conda explicit／env export。驗證新環境能沿用使用者W&B認證，記錄project／entity，不讀出或印出API key。

**執行命令**（已完成；重建環境優先執行`bash scripts/setup_s0.sh`，以下為低階步驟）：

```bash
git status --porcelain=v1
git rev-parse HEAD
git remote -v
conda env list
nvidia-smi
sha256sum Demonstrations/Main/FetchPush-v2.pkl
set -a
source .env
set +a
uv python install --no-bin 3.8.20
uv venv --python 3.8.20 --seed "$SPRED_ENV_PREFIX"
```

以下S0的constraints、hash lock、checks與重跑腳本**已建立並通過實測**；再次重建應使用已凍結lock，不無紀錄重新解析依賴：

```bash
uv pip compile --python "$SPRED_ENV_PREFIX/bin/python" repro/requirements-reproduction.in -c repro/requirements-constraints.txt --generate-hashes -o repro/requirements.lock.txt
uv pip sync --python "$SPRED_ENV_PREFIX/bin/python" repro/requirements.lock.txt
uv pip check --python "$SPRED_ENV_PREFIX/bin/python"
MUJOCO_GL=egl "$SPRED_ENV_PREFIX/bin/python" -m repro.checks env --env FetchPush-v2 --episodes 2 --video artifacts/s0/random-policy.mp4 --out artifacts/s0/env-smoke.json --wandb-online
uv pip freeze --python "$SPRED_ENV_PREFIX/bin/python" > artifacts/s0/installed-packages.txt
```

**交付物**：環境lock／manifest、來源snapshot、相容性變更紀錄、smoke JSON、可播放隨機policy影片、五方法狀態清單（不能將缺失四法標PASS）。

**驗收**：CUDA只看見實體GPU1且torch更新成功；v2沒有自動升版；兩個50步episode reset／step／reward／truncate一致；RGB影片可播放；`uv pip check`通過或每項未通過有明確解決；lock可重建，`.env`與W&B設定可沿用；既有環境未變。隨機policy不要求成功。

**失敗診斷**：找不到env先看registry／entry point及實際interpreter；ABI問題看Python／NumPy／wheel，不換任務；GL錯誤查EGL library、device、DISPLAY／OSMesa；CUDA錯誤查torch build與driver，而非只看nvidia-smi。依賴補丁分別標runtime／render／unused-package，不動算法。

**進S1條件**：環境及來源可鎖定，env smoke PASS。缺baseline不是S0失敗，但必須清楚列出。

## S1：論文設定與資料對齊

**目的**：把「文中描述」「公開碼實際行為」「我們的重建假設」轉成單一可審查protocol；不是為了接近數字選超參數。

**具體工作、模組**：

1. 將上方配置表轉為`configs/fetchpush.yaml`，另以`repro/protocol.yaml`記錄逐字段的來源與理由；在`configs/fetchpush.yaml`內按方法設定network、critic數、資料流、normalizer、LR、batch、warmup、UTD、policy／targets schedule、reward／HER／evaluation；對未知保留`null`加狀態，禁止runner用隱藏default補值。
2. 固定Main檔hash與schema；在鎖定環境驗證100×50的continuity、無跨episode HER、reward與terminal，輸出推定episode邊界與成功率。既有demo沒有完整MuJoCo state，不能假設可從每筆state精確重播物理軌跡。
3. task YAML的TD3區塊設`demo_path=null`、`normalizer_init=online_only`，程式必須不載入demo。其他方法維持固定demo buffer、不因seed生成新demo、不預訓練；demo是否另做HER以來源為準，現碼**沒有demo HER**，不能自行增加。
4. 解決tau、warmup單位、HER reward、hard／soft分母與SPReD weight梯度的證據／採用理由，以及supplement／main的lambda1與bootstrap差異。normalizer要保留原碼reset／next state／HER更新次數，不默默換成一個demo state只計一次的通用normalizer。
5. 對已查證的supplement／main差異建立來源對照；只有上游有新增證據時才重查，不重複無目的搜尋。缺baseline設定時，使用原法官方碼與原文產生最小、單一暫定配置。AWAC-r逐項定義demo重抽樣比例、actor和critic抽樣來源、advantage／V估計、beta、clip／softmax、policy density邊界、entropy、update cadence；RLPD逐項定義LayerNorm位置、10 critics／target subset、50:50 batch、G、targets cadence、entropy backup及actor eval rule。列清官方值與SPReD特定未知，不填「作者推薦」帶過。
6. Evaluation主設定先對齊公開入口：同一training seed的各方法用`seed+100`，每次評估前先seeded reset一次再丟棄，接著連續reset跑25 episodes；這是**每個training seed一組固定eval序列**，不是所有training seeds共用一個bank。可預先記錄reset／goal hash驗證相同初始條件；不要改成每集新seed而聲稱相同。固定成功取最後一步`info.is_success`，不用ever-success或return代替。AWAC／RLPD stochastic policy用何種deterministic action（mode／mean及squash）仍需指定並標依據。
7. 作者5個training seeds未找到時，正式固定0–4；pilot用1001，工程短跑1000，eval offset仍100。紀錄這是重現者選擇。列出無法對齊的資訊，包括seed、ddof、moving average方向、baseline細節，不能把未知混入已查證。

**命令：已實作並驗收**（先載入.env；重驗可直接用`bash scripts/check_s1.sh`）：

```bash
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks data --path "$SPRED_DATA_ROOT/Main/FetchPush-v2.pkl" --env FetchPush-v2 --out repro/data-manifest.json
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks protocol --config configs/fetchpush.yaml --protocol repro/protocol.yaml --out artifacts/s1/protocol-audit.json
```

**交付物**：`configs/fetchpush.yaml`、來源稽核用`protocol.yaml`、`sources.md`、`data-manifest.json`、`deviations.md`（區分環境相容／數值防護／工程／算法語義／來源未知），以及所有pending欄位清單。這是可追溯協議，不要求此時已完成五方法程式。

**驗收**：Main hash不變；TD3無demo資訊；每一配置有來源與status；所有影響訓練的null在實作前已解決或轉成有明確理由的`assumed`值；不得有「待看pilot成績再選」。原比較的未知即使採用假設，也仍留在fidelity缺口中。

**失敗診斷**：資料數量不同先查路徑／hash／是否混入ablation；0.20與reward占比不同先查episode成功定義；baseline設定查不到就記未知與重建方案，不拿另一任務default冒充FetchPush配置。若關鍵配置仍無法形成有依據的選擇，先完成可獨立進行的工程，暫不進正式比較。

**進S2條件**：五方法身分及暫定protocol完整可執行，所有差異可審查。不能把「有assumption」寫成完全忠實PASS。

## S2：補齊五方法與必要工程

**目的**：五種方法各有真實實作，單方法單seed可執行，且記錄／保存／評估不改變算法身分。

**具體工作、檔案**：

1. `repro/agents/deterministic.py`以作者Actor／VectorisedCritic包裝更新；原`SPReD.py`保留。TD3移植官方twin Q；Q-filter在此加點估計hard BC，嚴格區分Ens版本；AWAC-r從官方weighted log-likelihood移植且pretrain counters必須為0；RLPD保留自己的10 critics、LayerNorm及G次critic／一次actor排程。移植記來源commit、檔案、原設定和改動，不只改method字串。
2. 共用`env/data/replay/normalizer/evaluate`介面，只統一I/O及計數；不同batch、loss reduction、critic數、探索方式與更新節奏由method config決定。TD3單獨online路徑，不以batch_size_demo=0去碰無條件demo抽樣。normalizer同時保存count／mean／M2，checkpoint不能只存mean/std。
3. `train.py`由`launch.py`／`scripts/train.sh`呼叫，支援`--config --stage --method --seed --run-root --resume --video`；steps讀YAML、device與W&B mode讀`.env`，避免CLI再有一套超參數；`launch.py`讀manifest，預設只用`.env`選定的實體GPU1、一個process循序跑，所有stages都遵守。精確在budget停步，training和evaluation steps分開；在episode邊界順序為collect→HER→scheduled updates→eval→checkpoint。
4. 初期用可追溯replay；若更換環形buffer，驗證抽樣不放回、容量／HER淘汰順序、dtype和episode metadata。RLPD官方可放回抽樣不強迫改成SPReD的不放回；將其記為方法差異。
5. W&B沿用使用者已完成的login，必須`mode=online`，run id／project／method／seed／stage／protocol hash與本地對應，project取`.env`的`WANDB_PROJECT=spred-fetchpush`，entity空白則使用已認證預設。用`define_metric`明確綁定`train_env_steps`；保存完整resolved YAML至run.config並附config檔artifact。沒有認證、無權限或網路失敗時明確報錯並暫停訓練，不偷偷切offline；不重複要求登入、不印API key。terminal依使用者新要求每10秒顯示env steps、最近視窗SPS、loss、last eval與phase；loss尚未產生時顯示NA而非假0。
6. 每次eval append JSONL：checkpoint step、eval episode index／reset識別、return、length、final success、terminated／truncated、policy action rule。training記Q／target分布、grad norm、BC權重／accepted率、IQR／beta極值、飽和率與非有限事件，以及optimizer counters；不只記第一筆weight。
7. checkpoint使用atomic replace，包含online／target模型、所有optimizer（AWAC／RLPD需要的額外參數亦存）、normalizer、steps／updates／episode、Python／NumPy／torch CPU與所有CUDA RNG、env和action-space RNG、replay內容／寫入指標、demo hash、config／source／dependency hash、W&B id。用`resume='must'`接原W&B run與step，防重複metrics。
8. 優先只在完整episode／更新／eval結束後存checkpoint，避免為中途episode做MuJoCo全state序列化。仍須保存env RNG，恢復時不得多消耗一次reset而改變序列；若constructor有隱藏state，須驗證能重置一致。crash後回退到上次checkpoint所丟棄的真實interactions另記；無法精確續跑則該attempt標失敗並同seed完整重跑，不能宣稱回退後仍只有1M物理step呼叫。見S4 attempt規則。

**少量必要測試**（`repro/test_s2.py`，可用stdlib unittest，涵蓋語義而非大量鏡像測試）：

| 測試組 | 必須能揭露的錯誤 |
| --- | --- |
| 算法身分／資料流 | TD3完全不開demo；TD3 actor只用Q1；Q-filter點估計而非ensemble mean；AWAC weighted logprob及零pretrain／持續resample；RLPD LayerNorm、實際1:1 samples及G:1更新counter |
| Hard／soft BC | 空／全／部分mask皆finite；固定已知action errors驗算accepted-only與full-batch分母、action維sum／mean、lambda2，tie條件明確；不能以通過測試為由改分母 |
| Weight／gradient | SPReD-E正常值與作者forward／actor gradient一致；A負／零／正、IQR零／極小、巨大ratio皆finite；只在中間區域算exp，正beta時飽和可用ln2界避免overflow；beta零分支規則與觸發次數明列。AWAC weights detach而SPReD作者路徑不detach |
| HER／episode／bootstrap | 用s與s'跨threshold的transition驗算兩種reward模式；relabel goal來自本episode final achieved goal；成功不終止、TimeLimit結束但bootstrap、真正terminated才關bootstrap；demo最後False不能被誤解為無episode邊界 |
| 互動與排程 | HER／eval不增加train counter；若保持原碼，5150步首次更新、每50步2critic/1actor；10000步應196critic／98actor更新；config實際傳入全部agent參數 |
| Resume／eval隔離 | 小型真實環境run連續與checkpoint續跑有相同下一段reset、action、batch索引、normalizer及counter；eval不改normalizer／train replay／training RNG；若GPU不能bitwise，先比狀態與輸入再界定可接受數值誤差 |

std/IQR防護、mask空值、exp overflow的補丁必須與算法選擇分開commit／紀錄；禁止用全域`nan_to_num`掩蓋來源，也不為性能額外加reward shaping或gradient clipping。

**命令：S2已實作並驗證**：

```bash
bash scripts/check_s2.sh --interface-root artifacts/s2/accepted-interface --resume-root artifacts/s2/accepted-resume
"$SPRED_ENV_PREFIX/bin/python" -m repro.test_s2
bash scripts/train.sh --config configs/fetchpush.yaml --stage interface --method sprede --seed 1000 --run-root artifacts/s2/accepted-interface
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method all --validate-only
```

1000步run只驗I/O／W&B／eval／checkpoint，若warmup未到，不宣稱驗過真實梯度；梯度由必要更新測試及S3驗證。

**交付物**：五方法實作、task YAML與Bash入口、統一CLI／manifest schema、tests、checkpoint schema、deviations更新、W&B online連結。尚無帳號認證時交付明確阻塞原因，先完成其餘工程。

**驗收**：必要測試通過；Bash可正確選全部／單方法／單seed、讀同一task YAML並保存解析結果；只能選中實體GPU1；已登入W&B的interface run在線可見，曲線橫軸及method／stage欄位正確；五方法名稱對應不同正確更新；數值／語義／工程改動可區分；未知config不能靜默取default；每個方法可構造、做更新、保存並載入。接口run成功不等於學會FetchPush。

**失敗診斷**：NaN先查mask／beta／logprob邊界／target finite，再看grad；RLPD慢先查G與jit／移植batch方式，不擅改UTD；resume不一致查隱藏reset、RNG消耗、replay排序及target／optimizer狀態。

**進S3條件**：工程測試PASS、W&B online已可用、已知語義沒有未解的程式錯誤。

## S3：短跑與訓練驗收

**目的**：先證明訓練可靠，再估計正式預算；工程PASS與性能重現PASS分開。

**具體工作、模組**：

1. task YAML的`stages.short`固定五方法、seed1000、各20000 steps（合計100k），runner由此展開`smoke.json`；不要手改manifest製造第二套參數，也不要根據方法擅自換seed。eval每5000步各25集，最後強制eval。若仍有工程疑點才延至50k並記錄YAML版本；10k雖可驗第一次更新，不能保證性能。W&B從此階段即可即時查看各方法曲線。
2. 每方法檢查actor／critic參數真的更新、有限loss和grad、replay／demo比例、HER reward樣本、normalizer統計、實際更新數、evaluation records與成功判準；將10k附近完整episode乾淨暫停的checkpoint續跑到20000（以實際保存step為準），對照同seed短測的狀態／指標，額外續跑驗證不併為正式seed。
3. 五方法短跑工程PASS後，各用獨立pilot seed1001跑200000 steps（合計1M）；看完整趨勢、BC／weight是否退化、Q尺度、動作飽和和多個時間點影片。所有方法都跑，不只挑SPReD-E。錄影由另行eval執行，不改train counter／RNG。
4. 記warmup、simulation、updates、eval、checkpoint及影片各耗時；以後段穩態SPS估算，不能用最初小buffer吞吐外推1M。測1M容量replay占用和checkpoint尺寸／I/O。只使用實體GPU1、一個process，不估算或啟用實體GPU0上的並行。
5. 可基於可驗證工程錯誤修補後重做受影響short runs；任何算法／protocol選擇需來源理由和新版本，不按pilot勝負調beta、tau、UTD、demo品質。pilot1001不納入正式0–4，也不得拿同seed挑出的漂亮設定當無偏正式結果。S4啟動前登錄S5使用的效果大小／實務差距口徑（例如絕對success差0.05，標為重現者尺度），不可看完正式結果再改。

**S3已實作並完成，以下命令可用**（重跑試驗請指定新的run-root）：

```bash
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method all \
  --run-root artifacts/s3/tmux-recheck-01 --video
# 完整S3排程入口；已完成的相同hash runs會略過。
bash scripts/check_s3.sh run --config configs/fetchpush.yaml
# 只重新驗收及產生圖／預算，不做訓練。
bash scripts/check_s3.sh report --config configs/fetchpush.yaml
```

**預算交付方式**：各方法有效SPS記為v_m，預估正式training wall time（循序）`sum_m(5*1e6/v_m)`；若v_m已含eval／checkpoint時間不可再重複加，若不含則分項加。主eval：每run 200次×25集×50步=250000 eval interactions；25 runs共6.25M，另記0-step diagnostic／影片。short20k及pilot200k合計1.1M training interactions，另加必要resume對照；正式25M仍獨立。

**交付物**：五方法raw pilot curves、loss／Q／weight診斷、checkpoint／resume比較、固定eval場景影片、SPS／GPU及記憶體／磁碟估算，給出只用實體GPU1循序執行的預計牆鐘範圍。文中其他硬體／其他任務的吞吐不當成本機承諾。

**驗收**：工程PASS=無NaN、資料流和計數正確、eval／logging／影片／resume可用。此時允許success低；短跑沒成功不能當作算法失敗。pilot有可解釋曲線且不存在已知工程錯誤即可討論正式凍結，不能以「先達論文均值」當門檻。

**失敗診斷順序**：hash／schema／normalizer → HER reward／termination → 實際抽樣與loss尺度 → gradients／weights／Q → update-to-data counters → eval seed／action／成功定義 → 影片中的動作與方塊。排除這些後仍差，記錄性能落差及來源未知，不事後換expert資料或增加互動。

**進S4條件**：工程PASS、完整pilot與資源估算、protocol/config/source hashes已凍結；重要未知已解決或明列為重建假設，報告可達的忠實性等級。只有使用者後續指定正式階段才開始25 runs。

## S4：正式五方法比較

**目的**：以凍結設定完成可追溯的25個run，嚴格比較1M互動時的結果。

**具體工作、檔案**：

1. 從已凍結的`configs/fetchpush.yaml`之`stages.formal`產生`formal-v1.json`，展開恰好5 methods×seeds[0,1,2,3,4]，只用實體GPU1循序執行；每run獨立模型、optimizer、normalizer及online replay，固定demo檔可唯讀共用。記錄source commit＋dirty diff hash、依賴lock、protocol/config hash、實體GPU UUID／程序device、seed、eval seed規則、run id、attempt、1M budget。W&B的formal group只含這25個training runs，與short／pilot分開。
2. 首選作者公開的5個seeds；本次未找到則0–4，凍結後不變。所有正式run從頭開始，不能接pilot checkpoint。
3. `train_env_steps`只在training env.step成功回傳時+1；HER、demo rows、optimizer steps與eval一律另外計數。固定horizon50時1M=20000 episodes；若發生非預期early termination，停下診斷，不用episode×50偽造env steps。
4. evaluation依S1協議，每5000步25 episodes，policy不加探索noise；最後1M完成其scheduled updates後eval並保存`step-1000000`。比較採**此一checkpoint的該次25集平均final success**，不是近幾次平均、best checkpoint、1M後更多訓練或最高seed。
5. 每run保留最少最近可恢復checkpoint與最終1M checkpoint；中間eval checkpoint可按凍結保留規則輪替，metrics／eval raw records不可刪。checkpoint／replay儲存預算由S3尺寸估，不要求保存所有200個完整replay副本。
6. crash／NaN／W&B中斷寫incident，列time、step、原因、恢復點、損失步數及所有attempt的實際interactions。優先在episode邊界精確恢復。若需回退或整run重跑，將原attempt標失敗、保留紀錄，同method／seed重跑；只有工程故障可替換attempt，不以低分為理由。成功attempt必須精確1M，實際總預算包含失敗attempt並另報，不能藏成25M內。
7. 正常低分seed全部保留。期間不因表現改超參數。修正算法或protocol建立v2，保留v1；所有受影響method×seed重跑。若共用HER／normalizer／evaluation修正則五方法全部受影響，不混成一張v1/v2平均表。

**命令：入口已實作，正式執行仍受S3與設定凍結閘門保護**：

```bash
bash scripts/train.sh --config configs/fetchpush.yaml --stage formal --method all --validate-only
bash scripts/train.sh --config configs/fetchpush.yaml --stage formal --method all
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks runs --manifest repro/manifests/formal-v1.json --expected-runs 25 --expected-train-steps 1000000 --out artifacts/s4/completeness.json
```

全部命令透過`.env`只暴露實體GPU1，程序內`cuda:0`即該卡；不使用兩GPU排程。manifest有既存成功run時跳過且核對hash，不覆寫。未完成seed明列缺失，不拿其餘seed假裝n=5。

**交付物**：25-run manifest、raw metrics／stdout、每episode eval records、最終models與normalizers／replay、可恢復checkpoint、W&B online run links、incidents及總interactions帳目。

**驗收**：每method五個獨立有效training seeds、每成功attempt精確1M、config一致且沒有正式期間漂移、最終各25筆episode eval、所有crash／重啟與低分seed可追溯。S4完成只代表資料齊全，尚未宣稱性能重現。

**失敗診斷**：計數不符查HER／eval混算、resumed step重複、partial episode；seed缺失查process／磁碟／W&B；單一低分先保留並按S3證據診斷，不以「離群值」刪掉。

**進S5條件**：資料完整度PASS；若有不可修復失敗，可先做標示缺失的報告，但五seed正式結果與完全重現結論保持未完成。

## S5：統計、比較與重現結論

**目的**：交付可從raw records追算的Table 1與learning curves，並確保使用者在**W&B**看得到FetchPush的五方法比較圖；分開實作忠實性和數值接近程度。

**具體工作、檔案**：

1. 每method／seed的endpoint `p_s=sum(final_success_i)/25`；先有5個p_s，才計`mean(p_s)`和SD。主報sample SD（ddof=1），並附population SD（ddof=0），明列作者未公開ddof；不按哪個較接近論文選擇。25個eval episodes不是25個training seeds，125集也不是125個獨立訓練。
2. Table 1報告模板如下，重現值未跑前保持空白，禁止把target當結果。差距為重現mean−paper mean，單位亦可列百分點。

| 方法 | 論文mean ± SD（使用者指定且已核對） | 重現mean ± SD（n=5） | mean差距 | 忠實性偏差／結果狀態 |
| --- | --- | --- | --- | --- |
| SPReD-E | 0.984 ± 0.032 | 待S4 | 待計算 | 待protocol與數據驗收 |
| AWAC-r | 0.280 ± 0.076 | 待S4 | 待計算 | 原比較配置缺口須保留 |
| Q-filter | 0.792 ± 0.016 | 待S4 | 待計算 | 點估計與BC尺度重建須保留 |
| TD3 | 0.304 ± 0.272 | 待S4 | 待計算 | 無demo資訊洩漏須證明 |
| RLPD | 0.968 ± 0.016 | 待S4 | 待計算 | 原比較配置缺口須保留 |

3. `curves_raw.csv`每點真實env steps與五seed數值，繪五方法mean±跨seed SD，另保留每seed細線／原始JSONL。共同5000步grid不需要插值；缺點保留缺失並標n，不填0或前值。圖橫軸可用1e6刻度，但資料存整數steps。
4. [Figure 1](https://arxiv.org/html/2509.15981v1#S6)說明5-point moving average，方向／edge處理未找到。主交付無平滑圖；另交付明列「每seed先做trailing 5-point、min_periods=5，再跨seed計mean／SD」的平滑圖，不宣稱精確還原作者padding。平滑圖從第5個eval點開始，不前向填補；Table 1 endpoint永遠用未平滑值。0.20 demo水平線標為固定資料參考。
5. 同時報工程／protocol／統計三層結論。先看資料、方法、step、evaluation一致性；再看五seed散布、absolute mean差距、方法間效果大小。提出並在S4前登錄描述性實務容忍範圍（例如success絕對差0.05，僅為重現者選擇，非論文規則），不要當作嚴格假設檢定。
6. 給每方法seed-level mean的95% t區間（n=5、df=4）及原始五個endpoint，說明成功率有界、n很小、近1時常態近似限制；可附seed bootstrap作敏感度，但不是放大eval episode樣本數。paper只有summary statistics、seed／ddof未知，不用mean±SD重疊作「已證實相等」，也不以paper mean是否落入區間作唯一PASS。若探索方法間差距，用training seed為單位；eval seed不同時不可把episodes硬配對。
7. 成功=已披露的protocol無實質缺口且主要效果／endpoint在預登錄尺度與不確定性下相容；部分重現=趨勢／結果接近但baseline或設定仍有實質未知／偏差，或部分方法未重現；未重現=工程通過且設定對齊後仍有實質性能落差，需報證據；工程未完成=無法做性能結論。超過論文不自動PASS，低於一個paper SD也不自動FAIL；五方法應逐一評級。
8. 每方法交付預先固定的seed0在1M的固定eval場景影片，無論成敗都保留；可另補最接近方法median endpoint的seed（事後規則必須明列），但不能只播最佳seed。影片是質性檢查，不能取代5seed統計；額外錄影eval steps另記。
9. `repro/README.md`從乾淨checkout說明來源commit、環境重建、data hash、Bash入口的全部／單方法／單seed／resume範例、YAML修改及凍結規則、統計／影片命令、W&B認證沿用需求與已知限制。`artifacts/s5/final_report.md`列paper／code差異、所有assumptions、crash、實際總預算、五方法結論及可驗證落差原因，不能事後調參覆蓋結果。
10. **W&B是必交成果，不只有本機圖檔**：建立同一project的比較Workspace／Report，保留25個formal training runs，依`method`分出五條線、橫軸`train_env_steps`、縱軸success rate 0–1，陰影為跨5個training seeds的SD；提供raw與明確5-point版本。確認原生grouped chart的SD／平滑／缺點處理與離線統計相同，不能把W&B預設EMA當成論文5-point moving average。另以`job_type=analysis`的彙整run上傳逐step的`mean/std/lower/upper/n` Table、原始及平滑的mean±SD圖、1M endpoint比較Table、CSV／PNG／PDF artifacts和代表影片；該run不計入25個training runs。若原生panel不能精確表達指定的ddof／平滑，精確圖仍須以已計算的圖像及Table在線呈現，並明標原生panel的口徑。最終交付可直接開啟的W&B project／比較頁／彙整run連結。

**命令：全部預計新增**：

```bash
"$SPRED_ENV_PREFIX/bin/python" -m repro.summarize --manifest repro/manifests/formal-v1.json --out artifacts/s5 --ddof 1 --also-ddof 0 --moving-average 5 --smoothing trailing --require-final-step 1000000 --wandb-mode online --publish-wandb
"$SPRED_ENV_PREFIX/bin/python" -m repro.evaluate --manifest repro/manifests/formal-v1.json --methods sprede,awac_r,qfilter,td3,rlpd --training-seed 0 --checkpoint-step 1000000 --video-dir artifacts/s5/videos --recording-only
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks runs --manifest repro/manifests/formal-v1.json --verify-report artifacts/s5 --out artifacts/s5/report-audit.json
```

`recording-only`不覆寫用於endpoint的原始25集；若要重新跑同一eval協議驗算，另存檔並確認checkpoint／normalizer相同。

**交付物**：W&B比較頁與彙整run連結、在線五方法mean±SD圖／1M表格／影片、每seed endpoint CSV、paper對照表、raw及平滑learning curves（PNG／PDF＋CSV）、最終報告、乾淨checkout重跑README與來源／環境manifest。圖對應使用者提供的Figure 1之FetchPush面板，本次是指定的五方法，不擴充其餘七個任務。

**驗收**：從raw records重算出相同mean／兩種SD；正式n=5、1M endpoint無挑選；平滑／原始區分且橫軸不是replay rows；W&B實際可見25個formal training runs與五方法比較，線／陰影／表格可與本機CSV相互核對，彙整run不混入training seeds；未知／修補版本／失敗紀錄完整。結論與證據相稱，而不是保證逐位吻合。

**失敗診斷**：endpoint與曲線尾端不同先查平滑與step選擇；SD不同查ddof及是否混入eval episodes；raw logs重算不符先停報表；偏差大優先用protocol、資料、counter、eval和影片解釋，沒有證據時保持未知。

**完成條件**：五方法資料與報告驗收完成；若有實質未知，明確交付「部分重現」及尚不能證明的部分，不把數字接近包裝成忠實重現。

## 下一步

**S3已完成工程驗收，不啟動S4。** 你可先在自己的tmux用新的`--run-root`重跑20k試驗，直接查看每10秒的step與SPS；命令見`repro/README.md`。後續指定S4時，先審查未解忠實性與AWAC估值診斷、記錄可宣稱的重現等級，再凍結協議／建立相符驗收來源及正式manifest；不得把S3單seed或中斷分支當成正式結果。
