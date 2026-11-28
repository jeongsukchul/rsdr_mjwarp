#!/usr/bin/env bash
# mjlab port on Cartpole: NoDR / UDR / RSDR (beta=-10) through mjlab's own `train` CLI.
# Runs are named <method>_s<seed> so scripts/compare_cartpole.py can find them.
#
#   SEEDS="0 1 2" scripts/run_mjlab_cartpole.sh                                   # parity, jax_compat
#   SEEDS="0 1 2" METHODS="udr rsdr" LOG_ROOT=runs/mjlab_consistent \
#     scripts/run_mjlab_cartpole.sh --agent.rsdr.set-const-mode consistent        # set_const comparison
#   TASK=Rsdr-Cartpole-Swingup LOG_ROOT=runs/mjlab_native scripts/run_mjlab_cartpole.sh
#   scripts/mps.sh start; MPS=1 PARALLEL=3 scripts/run_mjlab_cartpole.sh   # 3 runs at a time
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
SEEDS=${SEEDS:-"0 1 2"}
METHODS=${METHODS:-"nodr udr rsdr"}
TASK=${TASK:-Rsdr-Cartpole-Swingup-Parity}
LOG_ROOT=${LOG_ROOT:-runs/mjlab}
mkdir -p "$LOG_ROOT"
PARALLEL=${PARALLEL:-1}
export CUDA_VISIBLE_DEVICES=0 MJLAB_WARP_QUIET=1 PYTHONUNBUFFERED=1
if [ "${MPS:-0}" = 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/rsdr-mps-$USER/pipe}
  [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] || { echo "MPS daemon not running: scripts/mps.sh start" >&2; exit 1; }
fi
run_one() {
  local method=$1 seed=$2 sampler=$3; shift 3
  echo "=== $(date -Is) task=$TASK method=$method seed=$seed $*"
  local start status=0
  start=$(date +%s)
  # MuJoCo Warp prints a solver-iteration warning from the GPU for every world that hits
  # the limit (gigabytes per FR3 run); drop those lines from the log.
  set +e
  env -u PYTHONPATH .venv/bin/train "$TASK" --log-root "$LOG_ROOT" \
    --agent.seed "$seed" --agent.rsdr.sampler "$sampler" --agent.rsdr.sampler-seed "$seed" \
    --agent.rsdr.beta -10 --agent.run-name "${method}_s${seed}" "$@" 2>&1 \
    | grep --line-buffered -v -e "iterations limit reached" -e "To disable the print warning" \
    > "$LOG_ROOT/${method}_s${seed}.log"
  status=${PIPESTATUS[0]}
  set -e
  echo "=== done method=$method seed=$seed wall_s=$(( $(date +%s) - start )) exit=$status"
}
for seed in $SEEDS; do
  for method in $METHODS; do
    case $method in
      nodr) sampler=nominal ;;
      udr) sampler=uniform ;;
      rsdr) sampler=gmmvi ;;
      rsdrcost) sampler=gmmvi_cost ;;  # needs --agent.rsdr.sampler-score cost_raw
      rsdrkl) sampler=gmmvi_kl ;;
      *) echo "unknown method $method" >&2; exit 1 ;;
    esac
    if [ "$PARALLEL" -le 1 ]; then
      run_one "$method" "$seed" "$sampler" "$@"
    else
      while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n || true; done
      run_one "$method" "$seed" "$sampler" "$@" &
      sleep 20  # stagger env construction / graph capture
    fi
  done
done
wait
