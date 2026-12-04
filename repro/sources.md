# S1 設定來源與採用理由

唯一可編輯的訓練設定為 [`configs/fetchpush.yaml`](../configs/fetchpush.yaml)。`protocol.yaml`記錄來源、衝突和選擇理由，以`selected_ref`引用設定，不是另一份可獨立修改的訓練配置。完整逐字段來源由`repro.checks protocol`輸出；所有baseline的FetchPush配置未知仍保留在`fidelity-gaps.md`。

## 來源固定方式

- SPReD本地／作者main：`4a94e99da64523da66c07fa73355ab2bfb31b301`。保留原始agent、兩個入口及requirements，不直接import會執行訓練的`Standard_test.py`。
- [正式論文](https://proceedings.nips.cc/paper_files/paper/2025/file/7554259f1a08e2c679398722669c63c7-Paper-Conference.pdf)與[supplementary ZIP](https://proceedings.nips.cc/paper_files/paper/2025/file/7554259f1a08e2c679398722669c63c7-Supplemental-Conference.zip)已於S0封存並核對SHA-256，見`artifacts/s0/sources.json`。本次使用同一批來源，不無目的改追其他版本。
- TD3：[官方固定commit](https://github.com/sfujim/TD3/tree/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16)。保留twin critics／target min／actor Q1，沒有demo。
- Q-filter：[原文§IV Eq.6–8](https://arxiv.org/pdf/1709.10089)及SPReD §3。未找到原作者專案頁的官方實作連結，沒有把第三方程式標成官方。
- AWAC：[原文Appendix B／Table II](https://arxiv.org/pdf/2006.09359)、[官方RLKit固定commit](https://github.com/rail-berkeley/rlkit/tree/ac45a9db24b89d97369bef302487273bcc3e3d84)。已核對trainer、GaussianPolicy、Mlp及fanin_init，沒有照抄含pretraining的範例。
- RLPD：[原文§4、Appendix B.2](https://proceedings.mlr.press/v202/ball23a/ball23a.pdf)、[官方固定commit](https://github.com/ikostrikov/rlpd/tree/c90fd4baf28c9c9ef40a81460a2e395092844f88)。已核對LayerNorm位置、Xavier初始化、policy distribution、target／actor／temperature更新與deterministic eval。
- 18個官方baseline檔案均按Git blob SHA-1驗證到原始位元（包括CRLF）；另存SHA-256、URL、commit、檔案路徑與三篇baseline PDF於`repro/source-manifest.json`及`artifacts/s1/sources/`。這些是稽核來源，不是已移植的agent。

## 主profile與來源衝突

| 問題 | 證據 | 本次候選採用 |
| --- | --- | --- |
| tau | main／supplement為0.005；SPReD Appendix C為0.001 | 0.005，公開main起點 |
| lambda1 | main與paper為0.001；supplement為0.01 | 0.001，不宣稱知道Table1實際入口 |
| bootstrap | main只用terminated；supplement的online rows用terminated OR truncated | main語義；episode以兩者OR結束，TimeLimit仍bootstrap |
| HER reward時序 | main用current achieved goal；locked env與原demo用next achieved goal | 主profile明確保留legacy current語義；不悄悄修成新版本 |
| warmup | main判斷含HER的replay length嚴格大於10240 | 固定50步episode時5150真實steps首次更新 |
| 更新節奏 | main每episode做2個critic rounds，每2 rounds做1次actor／targets | 不改成每step更新2次；在1M共39796／19898 rounds |
| SPReD-E權重 | main的weight沒有detach，BC平均action維再平均demo batch | 保留這兩個梯度／尺度語義；數值防護另列，不改成AWAC式detach |
| normalization | main用Welford、population variance，reset／next／HER各自更新 | demo方法先以5000筆state／goal初始化，TD3只由online累積；eval凍結 |

以上是「公開碼可追溯候選」，不是宣稱完全paper一致。HER時間差已用資料構造的final-goal relabel診斷驗算：5000筆中current／next有67筆reward不同。**這是診斷計算，不是對demo新增HER，也不是已觀察到的online training錯誤筆數。** 原資料保持不變。

## 四個缺失baseline的候選重建

| 方法 | 選定配置與依據 | 仍屬假設的部分 |
| --- | --- | --- |
| TD3 | 官方2 critics、actor Q1、無BC；任務batch1024、gamma0.98、LR0.001及episode更新節奏來自SPReD配置 | SPReD缺少本方法路徑，無法證實其Table1全部超參數 |
| Q-filter | 點估計Q1、嚴格`>`；依SPReD§3的full-demo expectation，BC為action平方距離sum再對128筆mean；lambda1/2取其Appendix C | 原比較是否DDPG或TD3、critic、tie與分母未公布；本次用TD3 twin是重建假設 |
| AWAC-r | 原文TableII的actor／Q各4×256、gamma0.99、LR3e-4、tau0.005、actor decay1e-4；beta採原文manipulation的0.3；零pretrain、持續抽128demo＋896online | beta是否用0.3、demo比例與per-step更新時序不是SPReD特定證據 |
| RLPD | 原法10 critics、LayerNorm、128online＋128demo、G20、一次actor／temperature；gamma0.99、LR3e-4、tau0.005 | 三層與無entropy backup取原法Adroit稀疏robotics設定轉用FetchPush；原SPReD實際UTD／depth／backup未知 |

**Q-filter尺度沒有強行統一**：SPReD-E原碼是action mean；本次Q-filter重建依SPReD文中向量平方範數使用action sum，相同全接受誤差下相差action_dim=4倍。原Q-filter Eq.8又是demo總和，與本次full-batch mean差ND=128倍。沒有以調lambda2掩飾這個未公布細節，也不將現有EnsQfilter的accepted-only mean當成點估計原碼。空mask時BC為0；正式結果必須揭露重建身分。

**AWAC actor不是SPReD的MSE**：`w=N*softmax((minQ(s,a_data)-minQ(s,a_policy))/beta)`，weights detach，loss為`-mean(w*sum_action_dims(log Normal(a_data|s)))`。V用一個policy sample，無額外deterministic policy gradient、無entropy tuning、無pretrain。官方GaussianPolicy只有**mean經tanh**，分布本身是Normal；std為state-independent trainable logits，`log_std=-6+6*sigmoid(logits)`，初始logits=0。故資料恰在±1的分量不需arctanh，也不裁切示範。執行動作clip後存實際執行值，critic內的policy samples不額外clip；這是已揭露的FetchPush adapter決策。

AWAC初始化沿官方Mlp：hidden bias=0、hidden weight的uniform bound依官方`fanin_init`使用weight的rows；actor head weight半寬0.001、critic head半寬0.003，output bias=0。不是把所有方法初始化統一為SPReD ensemble。

**RLPD保留原法差異**：Dense→LayerNorm→ReLU，每hidden layer一組、actor不做LayerNorm；LayerNorm epsilon明設1e-6。target每個critic round更新；G個mixed minibatches後只做一次actor與temperature，actor用最後一個mixed minibatch。squashed Gaussian的eval取`tanh(mean)`，原法就如此定義mode。保留原temperature學習不代表加入新的temperature方法。

原RLPD state-based G20在本候選1M有1990萬critic rounds，而SPReD-E只有39796，約500倍。SPReD耗時圖不足以證明其FetchPush採何UTD；不能從「作者推薦」或耗時倍數反推成已確認值。S3必須量測成本；不為了匹配論文結果或時間而事後改G。

## Evaluation與統計

每5000真實training steps評估25集，episode最後的`info.is_success`為成功指標，不用ever-success或reward占比代替。每training seed使用`seed+100`，先丟棄一次seeded reset再連續reset25集；五方法在同training seed對齊，不把五個training seeds改成相同bank。`repro/eval-bank.json`保存125個reset指紋與goal；6250次zero-action診斷步確認step不消耗env RNG，未訓練或評估任何候選policy性能。

SPReD-E／TD3／Q-filter取deterministic actor；AWAC取Gaussian mean；RLPD取tanh(mean)。後兩者是原法eval規則轉用SPReD比較，仍揭露其特定設定未知。eval不能更新normalizer、training RNG或replay。

正式seeds預先固定0–4，pilot1001、短跑1000；作者實際列表未知。1M endpoint只用該次原始25集平均，不挑最好checkpoint。跨5個training seeds主報ddof=1，另附ddof=0；Figure1方向／padding未知，另交付明標trailing五點且min_periods=5的圖，endpoint表不平滑。

`artifacts/s1/sd-grid-inference.json`另做條件推算：若Table1每seed確為單次25集的未平滑endpoint、且只作三位小數四捨五入，五方法都有符合paper mean／SD的ddof0整數成功筆數組合；SPReD-E、AWAC-r、Q-filter、RLPD在ddof1下沒有組合。這**支持但未證實**作者可能用population SD；若作者先平均多次evaluation，整數grid假設就不成立。沒有因此把主報口徑改成較接近paper的那個，也不把推算組合當成作者真實seed結果。

## S1通過代表什麼

代表來源、資料、唯一YAML、可解析配置、逐字段分類與影響忠實性的缺口都已明確，可進S2實作；**不代表四個缺失baseline已實作、正式設定已凍結、或Table1已忠實重現**。S2驗證更新語義，S3驗證工程／pilot後才凍結正式版本。沒有執行teacher查詢、pretraining或RL長跑。
