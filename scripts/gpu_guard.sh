#!/usr/bin/env bash
# GPU guard: every 7 min, if *my* processes are on GPU 0 AND GPU 1 at the same
# time, kill *my* processes on GPU 0. Never touches other users' processes.
# Usage: nohup scripts/gpu_guard.sh > ~/gpu_guard.log 2>&1 &
#        DRY_RUN=1 scripts/gpu_guard.sh   # only report, never kill
set -u

GPU0_UUID="GPU-e210c744-ce0f-b76f-fb00-ef838c014d81"   # senior's GPU
GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"   # mine
INTERVAL="${INTERVAL:-420}"                             # 7 minutes
ME="$(id -un)"
DRY_RUN="${DRY_RUN:-0}"

log() { echo "[$(date '+%F %T')] $*"; }

# Print PIDs owned by $ME on the given GPU UUID.
my_pids_on() {
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits 2>/dev/null |
  while IFS=', ' read -r uuid pid; do
    [[ "$uuid" == "$1" && -n "$pid" ]] || continue
    owner="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')"
    [[ "$owner" == "$ME" ]] && echo "$pid"
  done
}

log "gpu_guard started (user=$ME, interval=${INTERVAL}s, dry_run=$DRY_RUN)"
while true; do
  mapfile -t on0 < <(my_pids_on "$GPU0_UUID")
  mapfile -t on1 < <(my_pids_on "$GPU1_UUID")
  if (( ${#on0[@]} > 0 && ${#on1[@]} > 0 )); then
    log "VIOLATION: mine on GPU0=[${on0[*]}] and GPU1=[${on1[*]}]"
    for pid in "${on0[@]}"; do
      # Re-check owner right before killing (PID may have been reused).
      owner="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')"
      [[ "$owner" == "$ME" ]] || { log "skip $pid (owner '$owner')"; continue; }
      log "kill $pid: $(ps -o args= -p "$pid" | cut -c1-150)"
      [[ "$DRY_RUN" == 1 ]] && continue
      kill -TERM "$pid" 2>/dev/null
      sleep 15
      kill -0 "$pid" 2>/dev/null && { log "SIGKILL $pid"; kill -KILL "$pid" 2>/dev/null; }
    done
  else
    log "ok (GPU0 mine: ${#on0[@]}, GPU1 mine: ${#on1[@]})"
  fi
  sleep "$INTERVAL"
done
