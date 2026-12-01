#!/usr/bin/env bash
# Replication of "Observing and Controlling Features in VLA Models" (Buurmeijer et al. 2026), part 1:
# observability probes + offline steering checks on pi0.5 or SmolVLA (LIBERO).
#
#   MODEL=smolvla bash setup/vast/run_feature_control.sh smoke     # tiny run of all 3 steps (pipeline check)
#   MODEL=smolvla bash setup/vast/run_feature_control.sh collect   # activations for N_EPISODES episodes
#   MODEL=smolvla bash setup/vast/run_feature_control.sh probe     # linear observers per layer (CPU), every pooling
#   MODEL=smolvla bash setup/vast/run_feature_control.sh sweep     # output-sensitivity sweep + controller check
#   MODEL=smolvla bash setup/vast/run_feature_control.sh all       # collect -> probe -> sweep -> pack
#   MODEL=smolvla bash setup/vast/run_feature_control.sh pack      # ~/results_fc_<run>_<date>.tgz (no activations)
#
# Settings (environment variables, optional):
#   MODEL=pi05 (default) | smolvla      picks POLICY / RUN / POOLINGS below
#   POLICY  DATASET=lerobot/libero  N_EPISODES=400  STRIDE=10  RUN  POOLINGS (comma list, first must be 'all')
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
# shellcheck disable=SC1091
source "$REPO_ROOT/setup/vast/_conda_env.sh"
load_conda
activate_env lerobot || exit 1
cd "$REPO_ROOT"
export MUJOCO_GL=egl
export PYTHONWARNINGS="ignore::FutureWarning"  # scikit-learn/transformers deprecation notices flood the log

MODEL="${MODEL:-pi05}"
case "$MODEL" in
  pi05)    DEF_POLICY=lerobot/pi05_libero;            DEF_RUN=pi05_libero;    DEF_POOLINGS=all ;;
  smolvla) DEF_POLICY=HuggingFaceVLA/smolvla_libero;  DEF_RUN=smolvla_libero; DEF_POOLINGS=all,no_state,images ;;
  *) echo "MODEL must be pi05 or smolvla (got '$MODEL')"; exit 1 ;;
esac
POLICY="${POLICY:-$DEF_POLICY}"
DATASET="${DATASET:-lerobot/libero}"
N_EPISODES="${N_EPISODES:-400}"
STRIDE="${STRIDE:-10}"
RUN="${RUN:-$DEF_RUN}"
POOLINGS="${POOLINGS:-$DEF_POOLINGS}"
LOGS="feature_control/logs"
S="feature_control/scripts"
echo ">>> MODEL=$MODEL POLICY=$POLICY DATASET=$DATASET RUN=$RUN POOLINGS=$POOLINGS"

probe_all() {  # $1 = run dir, rest = extra args
  local d="$1"; shift
  local p
  for p in ${POOLINGS//,/ }; do python $S/probe.py --run "$d" --pooling "$p" "$@" || return 1; done
}
sweep_all() {
  local d="$1"; shift
  local p
  for p in ${POOLINGS//,/ }; do
    python $S/sweep.py --run "$d" --pooling "$p" "$@" || return 1
    python $S/plot_frames.py --run "$d" --pooling "$p" || echo "!! plot_frames failed for $p (logs are still saved)"
  done
}

smoke() {
  local d="$LOGS/smoke_$MODEL"
  echo ">>> SMOKE: 6 episodes, 48 frames, 2 layers in the sweep"
  python $S/collect.py --policy "$POLICY" --dataset "$DATASET" --n_episodes 6 --stride 10 --max_frames 48 \
      --poolings "$POOLINGS" --out "$d" \
    && probe_all "$d" --test_frac 0.34 \
    && sweep_all "$d" --n_frames 8 --layers 0,9 --alphas=-0.2,0.2 \
    && echo ">>> SMOKE OK (numbers are meaningless at this size, it only checks the pipeline)"
}
collect() {
  python $S/collect.py --policy "$POLICY" --dataset "$DATASET" --n_episodes "$N_EPISODES" --stride "$STRIDE" \
    --poolings "$POOLINGS" --out "$LOGS/$RUN"
}
probe() { probe_all "$LOGS/$RUN"; }
sweep() { sweep_all "$LOGS/$RUN"; }
pack() {
  local out="$HOME/results_fc_${RUN}_$(date +%Y%m%d_%H%M).tgz"
  tar czf "$out" -C "$REPO_ROOT/feature_control" --exclude='acts_*.npy' logs
  echo "Packed: $out ($(du -h "$out" | cut -f1))"
}

case "${1:-}" in
  smoke) smoke ;;
  collect) collect ;;
  probe) probe ;;
  sweep) sweep ;;
  all) collect && probe && sweep && pack ;;
  pack) pack ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
