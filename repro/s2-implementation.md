# S2：五方法實作與驗收邊界

日期：2026-12-03。設定唯一來源是`configs/fetchpush.yaml`；S1候選值不因介面分數改動。正式比較尚未凍結，S3／S4／S5尚未執行。

## 方法來源與差異

| 方法 | 分類 | 實作 | 保留的身分／限制 |
| --- | --- | --- | --- |
| SPReD-E | 作者原網路／更新adapter＋明列數值防護 | `agents/deterministic.py`直接import原`SPReD.Actor/VectorisedCritic` | 10 critics、online1024＋demo128分開MSE、actor ensemble mean、action-mean BC、未detach的exp/IQR權重、episode-end兩critic／一actor；正常更新與作者實測一致。不是聲稱未修改的原train函式。 |
| TD3 | 官方算法更新移植＋假定的SPReD任務介面 | 同檔的twin分支 | 2 critics、target min、actor Q1、delayed targets；不開demo檔、不讀demo統計。warmup／HER／episode cadence沿S1任務假設，非已確認原比較設定。 |
| Q-filter | 依論文重建 | 同檔的point Q1分支 | 2 critics、Q1 strict `>`、action-sum／full-demo-mean BC；空mask為0。不是現有EnsQfilter，也不是原Q-filter paper完整DDPG系統。 |
| AWAC-r | 官方RLKit更新移植＋持續resample adapter | `agents/awac_jax.py`（2026-12-07起JAX；原PyTorch版`agents/reference_torch/awac.py`僅作測試oracle） | 4×256 actor/Q、tanh mean但非tanh-transformed Gaussian、可訓練state-independent std；actor是detached advantage加權data-action logprob，不是DPG＋MSE。896 online＋128 demo、beta0.3、零pretrain；SPReD特定比例／排程仍未知。 |
| RLPD | 官方原法移植＋goal/HER adapter | `agents/rlpd_jax.py`（2026-12-07起依官方JAX learner結構實作；原PyTorch版`agents/reference_torch/rlpd.py`僅作測試oracle） | 10獨立3×256 critics，每hidden Dense→LayerNorm→ReLU；128:128、每互動G20 critic及target更新後一次actor／temperature；target隨機取2、critic不含entropy backup。這些是S1明列的稀疏robotics轉用假設，不是已取得SPReD FetchPush配置。 |

固定來源：SPReD `4a94e99da64523da66c07fa73355ab2bfb31b301`；TD3 `34770ccdcb51df6f6c7d85c1ba7e40d71b940d16`；RLKit/AWAC `ac45a9db24b89d97369bef302487273bcc3e3d84`；RLPD `c90fd4baf28c9c9ef40a81460a2e395092844f88`。原方法paper、具體檔案、Git blob與hash見[`source-manifest.json`](source-manifest.json)、[`sources.md`](sources.md)、[`protocol.yaml`](protocol.yaml)。RLPD的JAX→PyTorch初始化與RNG不宣稱跨框架位元一致；同機PyTorch checkpoint續跑另有精確測試。

RLPD原法的entropy temperature optimizer是其算法元件，沒有新增第六種temperature方法。1M候選排程為19,900,000個critic rounds及995,000個actor rounds，與SPReD-E的39,796／19,898不同；不得為了統一或縮短時間把G暗改。

## 資料與環境

- 固定Main demo檔在反序列化前驗SHA256，restricted unpickler只容許必要NumPy類別；5000 rows單獨存放，不對demo加HER。TD3直接返回，連開檔都不做。
- `normalizer.py`沿作者float64 Welford population variance；raw資料更新統計、輸入clip200／normalize／clip5。demo方法從5000起，TD3從0起；reset、每step next state及每筆HER都依S1順序更新。
- `replay.py`以ring取代list pop(0)，保留logical FIFO、每次insert淘汰與Python不放回sample結果；AWAC／RLPD使用各自可放回抽樣。original、HER、episode、row_id及terminated／truncated分開保存，sampling trace保存row IDs的hash與來源數量。
- `data.py`保留main的current achieved goal HER reward，最後next achieved goal作substitute goal，每original加一row；這個已知時序差異明列於G06，沒有暗改成next reward。實際step reward則來自鎖定環境。
- `train.py`將每次真實`env.step`才加train counter；HER rows／optimizer rounds與eval分開計。episode以terminated OR truncated結束；target只以terminated關閉bootstrap，TimeLimit仍bootstrap。
- `evaluate.py`每5000 training steps跑25集，final強制eval；seed+100丟棄一次reset再順序reset，取最後info.is_success。固定正式seed0–4的reset hash／goal會核對S1 bank；eval不更新normalizer／replay或training RNG。五方法各用自身既定deterministic evaluation action。

## 數值防護與算法變更分開

| 類型 | 實作／驗證 |
| --- | --- |
| SPReD-E數值防護 | 正beta只在`0≤A≤beta*ln2`算exp，其餘區域直接飽和；正常forward及actor gradient和原碼一致，無detach。beta0採預定A>0→1、其餘0，這是明列極限慣例；記beta min/max、zero count及weight飽和比例。極端導數若非有限則記incident並停止，不以epsilon或clipping偷偷換算法。 |
| Q-filter算法重建 | full-demo分母／action sum、strict greater及Q1是S1已聲明重建選擇；不能把改變原Ens accepted-only分母稱為純數值修補。空mask有限0是此重建公式的自然結果。 |
| AWAC／RLPD數值實作 | AWAC stable softmax、weights detach；原Gaussian在demo action±1仍有有限logprob。RLPD stable tanh Jacobian避免飽和action的log(0)，保留原log_std clip與temperature objective。 |
| 非有限事件 | loss／gradient／policy action／transition檢查；報錯、JSON事件與W&B failed狀態；不全域nan_to_num，不新加gradient clipping、reward shaping或額外actor objective。 |
| 作者其他variants | SPReD-P的std分母不在此次五方法範圍，沒有修改／宣稱驗收該分支；本次SPReD-E針對IQR，Gaussian方法保留各自既定std參數化。 |

## 工程交付

`scripts/train.sh`→`launch.py`→`train.py`；單一YAML、manifest預覽／讀回、單方法／子集合／全方法及stage內seed選擇。launcher以file lock只啟動一個訓練worker；CUDA只見實體GPU1的UUID，logical cuda:0。核心版本偏離S0、重複YAML key、未知字段或不支援語義即報錯。學習率、batch、架構寬度、gamma／tau、noise、warmup、G、loss係數均由task YAML提供；不另建各方法的可修改config。

每完整episode記錄JSONL／W&B：train steps、eval steps、original＋HER rows、normalizer count、各optimizer counters、action飽和率、loss／gradient／Q與target的mean/std/min/max及可用的BC診斷。terminal每10秒（`recording.terminal_interval_seconds`）顯示SPS／loss／eval；warmup不造假0 loss。W&B SDK必須online，已有登入沿用，初始化失敗無offline fallback；雲端讀回驗證summary、history、config hash、artifact。

完整checkpoint atomic replace，保存所有模型／targets／optimizer（含AWAC std與RLPD temperature）、normalizer、replay內容／指標、counter、四類global RNG、環境／action RNG與MuJoCo狀態、W&B id及code/config/runtime指紋。同hash及完整episode乾淨暫停點才可exact resume；`resume='must'`接回原run與event索引。Ctrl+C／SIGTERM等episode完成後保存，crash／SIGKILL不靜默rollback。完整replay檔案保留本機；W&B存index/hash而非宣稱全數雲端備份。

## 驗收覆蓋與未覆蓋

11組測試覆蓋normalizer／TD3不開demo、ring sampling／restore、hard BC分母／空mask、exp正常gradient／零IQR／overflow、HER current/next差異／bootstrap、作者SPReD-E更新parity、AWAC Gaussian／detach、RLPD LN scalar reference／stable logprob、五方法更新＋optimizer/RNG恢復、真實環境下一集恢復＋eval bank、schedule與設定拒絕、TD3／Q-filter只用Q1的身分檢查。

各方法另外1k真實互動，驗Bash／YAML／W&B／25集eval／影片／full checkpoint；只有AWAC-r在1000步觸發一次更新，其他方法未過warmup，故不以interface通過假稱長段訓練已穩定。AWAC-r連續1000與500＋500的全狀態精確比對，以及五方法有Adam state後的下一次更新比對，分別驗環境鏈路與optimizer恢復。

尚未覆蓋：20k實際warmup後長段訓練、200k pilot、1M replay規模／checkpoint成本、正式25 runs及性能統計。S1原作者配置／版本／統計口徑未知仍見[`fidelity-gaps.md`](fidelity-gaps.md)，S2工程PASS不會把它們變成已查證作者值。
