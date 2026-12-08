# 32環境採樣：使用方式與版本界線

> 2026-12-07：RLPD／AWAC-r learner改為JAX，實驗版本改為`s3-parallel32-jax-v1`（見`../roadmap/jax_migration_plan.md`）。下文採樣、HER、更新排程與checkpoint規則不變；JAX方法的暫停／續跑已在真實32-lane runner上驗證為bitwise相同（`repro/test_jax_learners.py`），本文末「GPU數值恢復留待使用者實測」對這兩個方法已不再成立。

使用者於2026-12-04要求加入32個training environments，自行在tmux測量速度；不執行GPU benchmark或完整訓練。實作只擴充原五方法，不新增PPO。

唯一調整處為`configs/fetchpush.yaml`的`environment.num_envs: 32`。設1會走既有單環境runner；設大於1會建立相應數量的CPU MuJoCo subprocesses，共用一個GPU learner。一次仍只訓練一種方法／一個training seed，只使用`.env`指定的實體GPU1。各CPU worker禁止使用CUDA；另有一個獨立evaluation env。

```bash
cd /home/kevinlien/Q_temperture
bash scripts/train.sh --config configs/fetchpush.yaml --stage short --method all \
  --run-root artifacts/s3/parallel32-recheck-01 --video
```

`--method all`可換為`td3`、`sprede`、`awac_r`、`qfilter`、`rlpd`或逗號子集合。每次改環境數／參數都選新root，避免覆寫或跳過舊結果。GPU被既有project launcher占用時會明確拒絕，請待原run結束再啟動。現有tmux程序已載入舊程式／設定，並不會中途變成32環境。

`short`仍為每方法合計20000真實training interactions，並非每個env各20000；每個完整vector batch最多新增32個interactions。最後不足32的batch只step需要的subset，因此不多跑、不把step向上取整。5000／10000／15000／20000各評估25集，eval步數另計。影片沿用short的10k／20k時點及原固定第一集。W&B online、每10秒terminal heartbeat、SPS／avg_SPS／phase／loss／eval保留；actor／critic更新計數只從terminal移除，JSONL／W&B仍保留以便驗收。

## 更新排程與HER

GPU對當批observation一次選動作；CPU環境同時step，再按固定lane順序把資料交給同一個learner。每lane獨立reset、50步horizon及HER episode buffer；不自動reset後覆蓋最後observation，也不跨lane取HER goal。

`execution.parallel_update_schedule: serial_equivalent_global_train_steps`明確保留原單環境的global step warmup起點與optimizer更新總數：SPReD-E／TD3／Q-filter首更5150、之後每50個全域互動做2個critic rounds／1個actor；AWAC-r首更1000，之後每互動各更新一次；RLPD首更5001，之後每互動20個critic rounds／1個actor。這不是每個vector tick只更新一次，不減少G20或統一critic數／batch／loss。

32條軌跡的episode結束時間分布與串行不同，HER只於各lane完成50步時加入。未完成軌跡不假裝成完整episode或提前產生HER。例如20k／32＝每lane625步，總計384個完整episode與800個未完成transition；預期原始20000筆＋HER19200筆，而非串行的40000筆。normalizer也按實際lane resets／完整HER更新。

因此保留的是全域interaction／optimizer預算，並非作者串行資料順序或bitwise曲線：lane seeds、批次動作使用同一更新前policy、HER進入replay時機與normalizer統計都會改變。新實驗版本`s3-parallel32-v1`是獨立採樣／吞吐候選，不回填既有S3的15個runs與驗收，也不允許直接拿單環境S3憑證啟動formal。

## 保存與恢復

checkpoint保存模型、optimizer、normalizer、replay、parent RNG、32個simulator／action RNG、lane cursor、current observations、未完成episode buffers及eval env。受控暫停於collector batch完成後保存，狀態為`paused_at_collector_boundary`；完整checkpoint可能包含未完成50步episode。`--resume`仍須同code／config／hardware／環境數，且從原目錄的乾淨暫停狀態恢復。不能直接拿舊單環境checkpoint接32環境，或在resume中改num_envs。

GPU數值恢復與完整五方法速度留待使用者實測，不宣稱此次已完成新的GPU驗收。子程序出錯會保留incident並停止；沒有靜默rollback或自動offline logging。

## 既有基準與檢查紀錄

`artifacts/parallel32/before/baseline.json`與CSV保存2026-12-04T11:19:16+08:00單環境snapshot：當時四個short runs完成、RLPD仍執行中，故其avg仍含warmup影響；欄位另存完整200k pilot平均與100k–200k後段SPS，適合公平比較。舊程式／YAML封存於`before/source/`。

變更前200k的`avg_SPS`＝200000／累積秒數，包含eval／checkpoint；後段SPS取100k–200k增量。兩者都是真實training interactions／秒，不是replay或optimizer steps。

已做7項CPU語義檢查：32個不同PID且無CUDA、lane0與serial相同狀態step比對、partial simulator／action RNG還原、lane-local HER、五方法batch action、更新數與精確evaluation／budget boundaries、terminal去除計數。其後新增的完整CPU runner測試因測試替身漏填硬體描述在step0中止，未做訓練；替身已修正並改為opt-in，依使用者指示未繼續執行訓練或GPU測試。原始log保留，不把它標為完整pipeline PASS。
