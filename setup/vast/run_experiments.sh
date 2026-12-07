#!/usr/bin/env bash
# Run OpenVLA / LIBERO experiments with sheet-compatible logging.
#
#   bash setup/vast/run_experiments.sh smoke      # 1 task, no video: ~3-5 min, checks everything works
#   bash setup/vast/run_experiments.sh baseline   # no intervention (control)
#   bash setup/vast/run_experiments.sh steer      # intervention DICT with coefficient COEF
#   bash setup/vast/run_experiments.sh all        # smoke -> baseline -> steer
#   bash setup/vast/run_experiments.sh sweep      # DICT at every alpha in COEFS
#   bash setup/vast/run_experiments.sh random     # matched random-neuron dicts (random_<DICT>_s<seed>) at RANDOM_COEFS
#   bash setup/vast/run_experiments.sh mi         # baseline -> sweep -> random -> pack (the whole MI replication)
#   RUNS="baseline up_10:2" bash setup/vast/run_experiments.sh runs   # given runs in order, then pack
#       (split work over servers; merge afterwards with libero_experiments/scripts/merge_logs.py)
#   bash setup/vast/run_experiments.sh pack       # pack all logs into ~/results_<date>.tgz for download
#
# Settings (environment variables, all optional):
#   EXP_AUTHOR="Mariia"  EXP_PRICE_PER_HOUR=0.40   -> written to the sheet row; price enables live $ estimate
#   DICT=up_10  COEF=4.0  TRIALS=1                 -> intervention dict, alpha, trials per task (10 tasks each)
#   COEFS="1 2 4 8"  RANDOM_COEFS="4"  RANDOM_SEEDS="0 1 2"   -> alpha grid for sweep / random
#   VIDEO=true|false                               -> save episode videos (default: on for steer, off for sweep/random)
#   EXP_GOAL="..."                                 -> hypothesis text for the sheet
#   MAX_TASKS=5                                    -> only the first N of the 10 tasks (cheaper)
# Use the same TRIALS and MAX_TASKS for baseline, sweep and random: runs are paired with the baseline by (task, init state).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
CONDA_DIR="${CONDA_DIR:-$HOME/miniconda3}"
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"
set +u; deactivate 2>/dev/null || true; conda activate openvla-interp; set -u  # conda activate.d scripts are not nounset-safe
# Template venvs (/venv/main) can stay first on PATH: put the env's bin/ first explicitly.
export PATH="$(conda env list | awk '$1=="openvla-interp" {print $NF}')/bin:$PATH"; hash -r

cd "$REPO_ROOT/openvla"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$REPO_ROOT/utils/libero_config"
export TOKENIZERS_PARALLELISM=false

CFG=libero_experiments/configs/runs/example_run.yaml
DICT="${DICT:-up_10}"
COEF="${COEF:-4.0}"
TRIALS="${TRIALS:-1}"
COEFS="${COEFS:-1 2 4 8}"
RANDOM_COEFS="${RANDOM_COEFS:-4}"
RANDOM_SEEDS="${RANDOM_SEEDS:-0 1 2}"
LOGS="libero_experiments/logs"

MAX_TASKS="${MAX_TASKS:-}"

run_eval() {
  local extra=()
  # MAX_TASKS=N: only the first N tasks of the suite (cheaper). Use the same value for baseline and steering runs.
  [ -n "$MAX_TASKS" ] && extra=(--override env.max_tasks="$MAX_TASKS")
  python libero_experiments/scripts/run_eval.py --config "$CFG" "${extra[@]}" "$@"
}

smoke() {
  echo ">>> SMOKE TEST (1 task, no video)"
  run_eval --override intervention.enabled=false --override env.max_tasks=1 \
    --override logging.save_video=false --goal "${EXP_GOAL:-Smoke test: перевірка, що все запускається}"
}

baseline() {
  echo ">>> BASELINE (no intervention), $TRIALS trial(s) per task"
  run_eval --override intervention.enabled=false --override env.num_trials_per_task="$TRIALS" \
    --goal "${EXP_GOAL:-Baseline: success rate OpenVLA на libero_10 без втручання}"
}

steer() {  # $1 = dict (default DICT), $2 = coef (default COEF), $3 = goal text (optional)
  local dict="${1:-$DICT}" coef="${2:-$COEF}"
  echo ">>> STEERING dict=$dict coef=$coef, $TRIALS trial(s) per task"
  run_eval --override intervention.enabled=true --override intervention.dict_name="$dict" \
    --override intervention.coef="$coef" --override env.num_trials_per_task="$TRIALS" \
    --override logging.save_video="${VIDEO:-true}" \
    --goal "${3:-${EXP_GOAL:-Чи змінює кластер $dict (α=$coef) поведінку робота у відповідному напрямку}}"
}

sweep() {
  echo ">>> ALPHA SWEEP dict=$DICT coefs=[$COEFS], $TRIALS trial(s) per task"
  local c failed=0 VIDEO="${VIDEO:-false}"  # many runs: no videos unless VIDEO=true
  for c in $COEFS; do
    steer "$DICT" "$c" "α-sweep: як $DICT (α=$c) змінює поведінку і success rate" || failed=1
  done
  return $failed
}

random_ctrl() {
  echo ">>> RANDOM-NEURON CONTROL for $DICT: seeds [$RANDOM_SEEDS], coefs [$RANDOM_COEFS]"
  local seeds_csv s c failed=0 VIDEO="${VIDEO:-false}"
  seeds_csv="$(echo $RANDOM_SEEDS | tr ' ' ',')"
  # Adds missing random_<DICT>_s<seed> dicts (existing ones are kept, so the neurons stay fixed across runs).
  python libero_experiments/scripts/make_random_dicts.py --source "$DICT" --seeds "$seeds_csv" || return 1
  for c in $RANDOM_COEFS; do
    for s in $RANDOM_SEEDS; do
      steer "random_${DICT}_s$s" "$c" \
        "Контроль: випадкові нейрони з тих самих шарів, що й $DICT (seed $s, α=$c), мають давати менший ефект" \
        || failed=1
    done
  done
  return $failed
}

runs() {  # RUNS="baseline up_10:2 random_up_10_s0:4" -> run each item in order, then pack
  [ -n "${RUNS:-}" ] || { echo "Set RUNS, e.g. RUNS=\"baseline up_10:2\""; return 1; }
  local r failed=0 VIDEO="${VIDEO:-false}"
  for r in $RUNS; do
    case "$r" in
      baseline) baseline || failed=1 ;;
      *:*) steer "${r%%:*}" "${r##*:}" || failed=1 ;;
      *) echo "!! bad RUNS item '$r' (use: baseline or dict:coef)"; failed=1 ;;
    esac
  done
  pack
  return $failed
}

pack() {
  local out="$HOME/results_$(date +%Y%m%d_%H%M).tgz"
  (cd "$REPO_ROOT" && git rev-parse HEAD > openvla/$LOGS/commit.txt 2>/dev/null || true)
  tar czf "$out" -C "$REPO_ROOT/openvla" "$LOGS"
  echo "Packed: $out ($(du -h "$out" | cut -f1))"
}

case "${1:-}" in
  smoke) smoke ;;
  baseline) baseline ;;
  steer) steer ;;
  all) smoke && baseline && steer && pack ;;
  sweep) sweep ;;
  random) random_ctrl ;;
  runs) runs ;;
  mi) baseline; sweep; random_ctrl; pack ;;  # keep going if one run fails; logs say which
  pack) pack ;;
  *) sed -n '2,22p' "$0"; exit 1 ;;
esac
