#!/usr/bin/env bash
# Prepare a second clone on the same machine; the original clone is only read.
#   bash scripts/setup_second_clone.sh /home/kevinlien/Q_temperture
# Reuses its Python environment, GPU/W&B settings and S2 acceptance record.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
original="$(cd -- "${1:?usage: $0 ORIGINAL_CLONE}" && pwd)"
[[ "$here" != "$original" ]] || { echo "Run this from the NEW clone." >&2; exit 1; }
[[ ! -e "$here/.env" ]] || { echo ".env already exists here; nothing changed." >&2; exit 1; }
settings="$(set -a; source "$original/.env"; printf '%s\n%s' "$SPRED_ENV_PREFIX" "$SPRED_OUTPUT_ROOT")"
prefix="${settings%%$'\n'*}"; output="${settings#*$'\n'}"
[[ -x "$prefix/bin/python" ]] || { echo "No Python environment at $prefix" >&2; exit 1; }
mkdir -p "$here/artifacts"
if [[ -f "$output/s2/acceptance.json" ]]; then
  mkdir -p "$here/artifacts/s2"
  cp "$output/s2/acceptance.json" "$here/artifacts/s2/acceptance.json"
else
  echo "Note: no S2 acceptance on this machine; scripts/train_teacher.sh works, train.sh short/pilot does not."
fi
{
  cat "$original/.env"
  printf '\n# Second clone: own code and outputs, shared Python environment.\n'
  printf 'SPRED_REPO_ROOT="%s"\nSPRED_DATA_ROOT="%s/Demonstrations"\nSPRED_OUTPUT_ROOT="%s/artifacts"\n' "$here" "$here" "$here"
  printf 'WANDB_DIR="%s/artifacts/wandb"\nSPRED_ENV_PREFIX="%s"\n' "$here" "$prefix"
} > "$here/.env"
echo "Ready: $here (Python: $prefix)"
