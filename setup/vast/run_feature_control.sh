#!/usr/bin/env bash
# Replication of "Observing and Controlling Features in VLA Models" (Buurmeijer et al. 2026), part 1:
# observability probes + offline steering checks on pi0.5 (LIBERO).
#
#   bash setup/vast/run_feature_control.sh smoke     # tiny run of all 3 steps (~10-15 min incl. 14 GB model download)
#   bash setup/vast/run_feature_control.sh collect   # activations for N_EPISODES episodes
#   bash setup/vast/run_feature_control.sh probe     # linear observers per layer (CPU)
#   bash setup/vast/run_feature_control.sh sweep     # output-sensitivity sweep + closed-form controller check
#   bash setup/vast/run_feature_control.sh all       # collect -> probe -> sweep -> pack
#   bash setup/vast/run_feature_control.sh pack      # ~/results_fc_<date>.tgz (without the big activation files)
#
# Controller on layers 4-8 (needs collect + probe first):
#   bash setup/vast/run_feature_control.sh ctrl48         # offline: sweep on CTRL_LAYERS + controller check per layer
#   bash setup/vast/run_feature_control.sh rollout_smoke  # LIBERO sim: 1 task, 1 trial, 120 steps, baseline + L8 (~5 min)
#   bash setup/vast/run_feature_control.sh rollout        # LIBERO sim: baseline vs controller on CTRL_LAYERS, all tasks
#   bash setup/vast/run_feature_control.sh rollout_par    # the same, split over PARTS processes on one GPU (faster)
#   bash setup/vast/run_feature_control.sh fc2            # rollout_par -> ctrl48 -> pack
#
# Settings (environment variables, optional):
#   POLICY=lerobot/pi05_libero  DATASET=lerobot/libero  N_EPISODES=400  STRIDE=10  RUN=pi05_libero
#   CTRL_LAYERS=4,5,6,7,8  MARGIN_SD=1.0  SUITE=libero_10  TRIALS=3  TARGETS=dz_high,dz_low
#   ALPHAS=""  (e.g. "-0.3,0.3": add fixed-shift conditions)  RANDOM_CTRL=0|1  (matched random-direction control)
#   N_TASKS=5  (rollout_par: only the first N tasks, cheaper)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
# shellcheck disable=SC1091
source "$REPO_ROOT/setup/vast/_conda_env.sh"
load_conda
activate_env lerobot || exit 1
cd "$REPO_ROOT"
export MUJOCO_GL=egl

# lerobot/pi05_libero ships no normalization stats: its actions come out unscaled and every LIBERO task fails.
POLICY="${POLICY:-lerobot/pi05_libero_finetuned}"
DATASET="${DATASET:-lerobot/libero}"
N_EPISODES="${N_EPISODES:-400}"
STRIDE="${STRIDE:-10}"
RUN="${RUN:-pi05_libero}"
LOGS="feature_control/logs"
S="feature_control/scripts"

smoke() {
  local d="$LOGS/smoke"
  echo ">>> SMOKE: 6 episodes, 48 frames, 2 layers in the sweep"
  python $S/collect.py --policy "$POLICY" --dataset "$DATASET" --n_episodes 6 --stride 10 --max_frames 48 --out "$d" \
    && python $S/probe.py --run "$d" --test_frac 0.34 \
    && python $S/sweep.py --run "$d" --n_frames 8 --layers 0,9 --alphas=-0.2,0.2 \
    && echo ">>> SMOKE OK (numbers are meaningless at this size, it only checks the pipeline)"
}
collect() { python $S/collect.py --policy "$POLICY" --dataset "$DATASET" --n_episodes "$N_EPISODES" --stride "$STRIDE" --out "$LOGS/$RUN"; }
probe() { python $S/probe.py --run "$LOGS/$RUN"; }
sweep() { python $S/sweep.py --run "$LOGS/$RUN"; }
CTRL_LAYERS="${CTRL_LAYERS:-4,5,6,7,8}"
MARGIN_SD="${MARGIN_SD:-1.0}"
SUITE="${SUITE:-libero_10}"
TRIALS="${TRIALS:-3}"
TARGETS="${TARGETS:-dz_high,dz_low}"
ALPHAS="${ALPHAS:-}"
RANDOM_CTRL="${RANDOM_CTRL:-0}"

ctrl48() {
  echo ">>> OFFLINE on layers $CTRL_LAYERS: output-sensitivity sweep, then the controller check per layer"
  python $S/sweep.py --run "$LOGS/$RUN" --layers "$CTRL_LAYERS" --tag _L48 || return 1
  local l failed=0
  for l in ${CTRL_LAYERS//,/ }; do
    python $S/sweep.py --run "$LOGS/$RUN" --skip_sweep --ctrl_layer "$l" --margin_sd "$MARGIN_SD" \
      --tag "_ctrl_L${l}_m${MARGIN_SD}" || failed=1
  done
  return $failed
}
rollout_args() {
  local a=(--run "$LOGS/$RUN" --suite "$SUITE" --margin_sd "$MARGIN_SD" --targets="$TARGETS")
  [ -n "$ALPHAS" ] && a+=(--alphas="$ALPHAS")
  [ "$RANDOM_CTRL" = "1" ] && a+=(--random_ctrl)
  echo "${a[@]}"
}
# stdin from /dev/null: if LIBERO ever prompts for its config, fail loudly instead of hanging in tmux
rollout_smoke() {
  echo ">>> ROLLOUT SMOKE: task 0, 1 trial, 120 steps, baseline + dz_high/dz_low at layer 8"
  # shellcheck disable=SC2046
  python $S/rollout.py $(rollout_args) --layers 8 --tasks 0 --trials 1 --max_steps 120 --tag _smoke < /dev/null \
    && echo ">>> ROLLOUT SMOKE OK (check the video in $LOGS/$RUN/rollout_smoke/videos: the arm should move sensibly)"
}
rollout() {
  echo ">>> ROLLOUT in $SUITE: baseline vs controller on layers $CTRL_LAYERS, $TRIALS trial(s) per task"
  # shellcheck disable=SC2046
  python $S/rollout.py $(rollout_args) --layers "$CTRL_LAYERS" --trials "$TRIALS" --tag "_L48_m${MARGIN_SD}" < /dev/null
}
# Same as rollout, but PARTS processes on one GPU, each on its own tasks. The GPU is idle most of an episode
# (the simulator runs on CPU), so this is ~PARTS times faster for the same price. PARTS defaults to what fits
# in GPU memory, measured by rollout_smoke (max 3).
auto_parts() {
  python - "$LOGS/$RUN/rollout_smoke" <<'EOF'
import glob, json, subprocess, sys
try:
    peak = max(json.load(open(f))["peak_gpu_mem_gb"] for f in glob.glob(sys.argv[1] + "/gpu_mem_*.json"))
    total = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]).split()[0]) / 1024
    print(max(1, min(3, int(total * 0.9 // (peak + 1.5)))))
except Exception:
    print(2)
EOF
}
rollout_par() {
  local parts="${PARTS:-$(auto_parts)}" n_tasks="${N_TASKS:-10}" tag="_L48_m${MARGIN_SD}" i groups pids=()
  [ "$SUITE" = "libero_90" ] && [ -z "${N_TASKS:-}" ] && n_tasks=90
  echo ">>> PARALLEL ROLLOUT in $SUITE: $parts processes, layers $CTRL_LAYERS, $TRIALS trial(s) per task"
  for i in $(seq 0 $((parts - 1))); do
    groups="$(python -c "print(','.join(str(t) for t in range($n_tasks) if t % $parts == $i))")"
    echo "    part $i: tasks $groups -> log $LOGS/$RUN/rollout_part$i.log"
    # shellcheck disable=SC2046
    python $S/rollout.py $(rollout_args) --layers "$CTRL_LAYERS" --trials "$TRIALS" --tag "$tag" \
      --tasks "$groups" --no_summary > "$LOGS/$RUN/rollout_part$i.log" 2>&1 < /dev/null &
    pids+=($!)
    sleep 20  # stagger model loading
  done
  echo "    progress:  tail -n 2 $LOGS/$RUN/rollout_part*.log"
  local failed=0 p
  for p in "${pids[@]}"; do wait "$p" || failed=1; done
  [ $failed = 0 ] || echo "!! a part failed (see its log). Re-running rollout_par resumes; finished episodes are kept."
  # shellcheck disable=SC2046
  python $S/rollout.py $(rollout_args) --layers "$CTRL_LAYERS" --trials "$TRIALS" --tag "$tag" --summarize_only
  return $failed
}

pack() {
  local out="$HOME/results_fc_$(date +%Y%m%d_%H%M).tgz"
  tar czf "$out" -C "$REPO_ROOT/feature_control" --exclude='acts_L*.npy' logs
  echo "Packed: $out ($(du -h "$out" | cut -f1))"
}

case "${1:-}" in
  smoke) smoke ;;
  collect) collect ;;
  probe) probe ;;
  sweep) sweep ;;
  all) collect && probe && sweep && pack ;;
  ctrl48) ctrl48 ;;
  rollout_smoke) rollout_smoke ;;
  rollout) rollout ;;
  rollout_par) rollout_par ;;
  fc2) rollout_par; ctrl48; pack ;;  # main result first; keep going if a step fails
  pack) pack ;;
  *) sed -n '2,23p' "$0"; exit 1 ;;
esac
