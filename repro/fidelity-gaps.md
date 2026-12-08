# S1 忠實性缺口

S1工程／文件驗收通過，不等於已取得所有作者設定。以下欄位已選定單一候選，沒有未解析的訓練null，但未知的原比較值仍屬未知；未根據任何訓練成績選參數。

| ID | 影響 | 狀態 | 缺口 |
| --- | --- | --- | --- |
| G01_author_execution_version | sprede, td3, qfilter, awac_r, rlpd | unresolved_original_setting | Table1使用main或supplement入口不明，lambda1與bootstrap有實質差異。 |
| G02_missing_baseline_implementations | td3, qfilter, awac_r, rlpd | resolved_as_explicit_candidate_assumptions_not_verified_author_values | 四個目標baseline本地缺碼；S1已定義可移植／重建配置，S2已實作候選並通過更新／資料流／恢復測試；原作者特定配置仍未確認。 |
| G03_awac_fetchpush_protocol | awac_r | unresolved_original_setting | 原比較的beta、架構、持續resample比例、warmup、收集更新節奏及eval action rule未公布。2026-12-07 fix200：更新節奏依Fig.4耗時推論為作者episode迴圈每episode 2次（見G04同一證據），其餘仍未知。 |
| G04_rlpd_fetchpush_protocol | rlpd | unresolved_original_setting | 原比較的UTD、depth、entropy backup與warmup未公布；本候選的20與三層／false是原法稀疏robotics轉用假設，不能從SPReD耗時圖反推出確值。**2026-12-07 fix200更新**：Fig.4耗時（RLPD 4.75h、AWAC-r 3.0h、TD3 2.5h／4M步）排除「每env step G20」（預估為論文多出時間的66倍）與AWAC-r「每step 1次」（35倍）；「每episode G20」（1.3倍）與AWAC-r「每episode 2次」（1.4倍）相符，見`repro/schedule_cost.py`、`artifacts/fix200/schedule-cost.json`。`configs/fetchpush-paperloop*.yaml`採此推論；仍是由耗時推得、非作者確認值，depth／entropy backup／warmup仍未知（S5備援設定見`configs/fix200-s5/`）。**2026-12-07 fix300**：改採事先登記的公平比較規則（`roadmap/roadmap_fix300.md`，L1 SPReD論文 > L2 RLPD論文／官方Adroit指令 > L3公平原則）。depth 3×256、entropy backup false、subset 2、γ 0.99、lr 3e-4、128+128、start_training 5000均取自RLPD官方Adroit設定（L2）；G20改在共用episode-end觸發（L1 Fig.4優先於L2）。fix200 S5 a1/a2/a3為依曲線挑選，違反規則F6，不採用；`repro/audit_fairness.py`對其判FAIL。fix200 pilot（seed 1001）RLPD 0.5在0.28M，論文約0.65M；此差距保留並揭露，不以調參消除。 |
| G09_rlpd_awac_her | rlpd, awac_r | disclosed_fairness_choice | SPReD論文只說sparse goal任務用HER，未說RLPD／AWAC-r是否也用；RLPD與AWAC原法都非goal-conditioned、無HER。fix300依公平原則F1讓五個方法共用同一套HER（collector層`shared.replay.her`，與方法無關）。若作者的RLPD沒有HER，可能解釋論文中RLPD較晚起飛；可另跑標明為「RLPD without HER」的sensitivity run驗證，但不作主結果。 |
| G05_qfilter_identity_and_loss_scale | qfilter | unresolved_original_setting | 原比較的DDPG或TD3、critic選擇、strict comparison與BC分母未知；本文重建不是現有EnsQfilter，也不偽裝為作者原碼。 |
| G06_legacy_her_reward | sprede, td3, qfilter, awac_r, rlpd | disclosed_selected_code_behavior | 為公開碼追溯性保留current achieved goal HER reward；與locked env及demo的next-goal reward不一致，必須在最終報告揭露。 |
| G07_seed_sd_smoothing | sprede, td3, qfilter, awac_r, rlpd | unresolved_original_setting | 作者training seeds、SD ddof與5-point方向／padding未公開；重現者已預先固定口徑。 |
| G08_baseline_runtime_port | awac_r, rlpd | jax_learners_validated_against_pytorch_oracle_not_bitwise_to_official | 原RLPD為JAX。2026-12-07起RLPD與AWAC-r改用JAX learner（RLPD依官方`sac_learner.py`結構一次jit完成G20），以先前通過S2的PyTorch版為oracle：同權重／batch／noise下梯度相對誤差≤1e-6。官方用Flax／TFP，本實作為純JAX pytree與等價穩定tanh log-density；亂數流與官方不同，不宣稱bitwise。AWAC沿官方GaussianPolicy。 |

## S2與正式比較的條件

S2已完成：候選五方法、單一YAML及Bash、W&B online、資料流／梯度／replay／HER／checkpoint恢復均已驗收。TD3實際loader不開demo且normalizer從0開始。可進S3的20k短跑；1k介面與synthetic更新並非性能重現。

S3短跑／pilot／成本估算現已完成工程驗收，設定仍未凍結，不能直接進S4。若原比較設定仍無法查明，後續最多主張「公開碼／原法重建下的部分重現」，即使平均值接近或超過論文也不改變此判斷。

若S2遇到必須改變本候選的語義，建立新版本並更新來源／測試，不自行把baseline改成同critic數、同UTD或同policy。數值修補與算法語義修正分開記錄，不新增本任務之外的controlled ablations。

## S3實測後仍需揭露的事項

- 200k／seed1001結果0.04／0.40／0.08／0.08／0.96，只作pilot診斷，不能與Table1的1M／5seed直接判定成功或失敗。SPReD-E梯度非零，但末次大多demo weights為0；原因仍未確認。
- AWAC-r的Q值有低於bounded-reward理論回報範圍的偏移，CPU固定checkpoint探針mean Q約-138.48。raw/clipped target action配對mean Q差僅約-0.012，無法證明clipping是主因。保留run與診斷，不換分布、不做Q clipping或調參；原FetchPush AWAC-r配置仍未知。
- RLPD早期學習遠快於論文曲線，並未消除G04配置缺口。其G20／10 critics／LayerNorm／50:50實際counter已驗證，但仍是明列的原法移植候選。
- RLPD pilot中斷後用140k完整checkpoint另建非正式fork，保留原145.1k分支並計入額外5128–5150次training與1250次eval互動。不能將其稱作精確200k物理互動，更不能沿用這種說法滿足S4精確1M。lineage與重疊數值一致證據見`artifacts/s3/recovery-*.json`。
- S3工程PASS且沒有已確認需要修改算法的程式錯誤；忠實性缺口與估值疑點不因此視為已解決。進S4前應明列能主張的重現等級，不能以完整忠實重現命名候選配置。
