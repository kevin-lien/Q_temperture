#!/usr/bin/env bash
# Automated pipeline:
#   1. Wait for active 54%-teacher seed-0 workers (PID 1344350) to log their 500k eval, then SIGTERM 1344350 cleanly.
#   2. Run remaining 54%-teacher seeds (1..4, 8 arms) to exact 500,000 steps (auto-skips completed seed 0).
#   3. Run 18% weak teacher (teachers/weak.npz) for all 8 arms x 5 seeds (0..4) to full 1,000,000 steps.
set -euo pipefail
cd /home/ronaldou/Q_temperture

ACTIVE_PID="${1:-1344350}"
MED_ROOT="/tmp2/ronaldou/Q_temperture/artifacts/exp2-nodemo"
WEAK_ROOT="/tmp2/ronaldou/Q_temperture/artifacts/exp2-nodemo-weak"
mkdir -p "$MED_ROOT" "$WEAK_ROOT"

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Queue started: watching PID $ACTIVE_PID until all 8 seed-0 runs log 500k eval..."

while ps -p "$ACTIVE_PID" >/dev/null 2>&1; do
  ready="$(python3 - <<'PY'
import json
from pathlib import Path
out = Path('/tmp2/ronaldou/Q_temperture/artifacts/exp2-nodemo')
arms = ('rand30', 'rand40', 'rand50', 'rand60', 'rand70', 'soft', 'hard', 'bc')
done = 0
min_step = 10**9
for arm in arms:
    mj = out / f's1-{arm}-0/metrics.jsonl'
    if not mj.exists():
        min_step = 0
        continue
    last_step = 0
    has_500k_eval = False
    for line in mj.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        s = int(r.get('train_env_steps', 0))
        if s > last_step:
            last_step = s
        if s == 500000 and r.get('eval/success_rate') is not None:
            has_500k_eval = True
    min_step = min(min_step, last_step)
    if has_500k_eval:
        done += 1
print(f"{done} {min_step}")
PY
)"
  done_cnt="${ready%% *}"
  min_step="${ready##* }"
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Phase 1: ${done_cnt}/8 seed-0 arms reached 500k eval (min_step=${min_step})"
  if [[ "$done_cnt" -eq 8 ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] All 8 seed-0 arms logged 500k eval! Sending SIGTERM to $ACTIVE_PID..."
    kill -TERM "$ACTIVE_PID" || true
    while ps -p "$ACTIVE_PID" >/dev/null 2>&1; do
      sleep 2
    done
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] PID $ACTIVE_PID exited cleanly."
    break
  fi
  sleep 15
done

# Give GPU processes a couple seconds to release CUDA contexts.
sleep 5

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Phase 2: Launching 54%-teacher remaining seeds (1..4) to 500k steps (K=8 on GPU 1)..."
LAB_GPU_INDEX=1 bash scripts/run_exp2_nodemo.sh \
  --teacher teachers/medium.npz \
  --stop-after-env-steps 500000 \
  --run-root "$MED_ROOT" \
  --max-concurrent 8 \
  >> "$MED_ROOT/launcher.log" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Phase 2 COMPLETE (all 40 medium-teacher runs at 500k)."
sleep 5

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Phase 3: Launching 18% weak-teacher (teachers/weak.npz) for 8 arms x 5 seeds to 1M steps (K=8 on GPU 1)..."
LAB_GPU_INDEX=1 bash scripts/run_exp2_nodemo.sh \
  --teacher teachers/weak.npz \
  --run-root "$WEAK_ROOT" \
  --max-concurrent 8 \
  > "$WEAK_ROOT/launcher.log" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Phase 3 COMPLETE (all 40 weak-teacher runs at 1M)."
