#!/usr/bin/env bash
# mjlab port on Cartpole: NoDR / UDR / RSDR (beta=-10) through mjlab's own `train` CLI.
# Runs are named <method>_s<seed> so scripts/compare_cartpole.py can find them.
#
#   SEEDS="0 1 2" scripts/run_mjlab_cartpole.sh                                   # parity, jax_compat
#   SEEDS="0 1 2" METHODS="udr rsdr" LOG_ROOT=runs/mjlab_consistent \
#     scripts/run_mjlab_cartpole.sh --agent.rsdr.set-const-mode consistent        # set_const comparison
#   TASK=Rsdr-Cartpole-Swingup LOG_ROOT=runs/mjlab_native scripts/run_mjlab_cartpole.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
SEEDS=${SEEDS:-"0 1 2"}
METHODS=${METHODS:-"nodr udr rsdr"}
TASK=${TASK:-Rsdr-Cartpole-Swingup-Parity}
LOG_ROOT=${LOG_ROOT:-runs/mjlab}
mkdir -p "$LOG_ROOT"
export CUDA_VISIBLE_DEVICES=0 MJLAB_WARP_QUIET=1 PYTHONUNBUFFERED=1
for seed in $SEEDS; do
  for method in $METHODS; do
    case $method in
      nodr) sampler=nominal ;;
      udr) sampler=uniform ;;
      rsdr) sampler=gmmvi ;;
      *) echo "unknown method $method" >&2; exit 1 ;;
    esac
    echo "=== $(date -Is) task=$TASK method=$method seed=$seed $*"
    start=$(date +%s)
    env -u PYTHONPATH .venv/bin/train "$TASK" --log-root "$LOG_ROOT" \
      --agent.seed "$seed" --agent.rsdr.sampler "$sampler" --agent.rsdr.sampler-seed "$seed" \
      --agent.rsdr.beta -10 --agent.run-name "${method}_s${seed}" "$@" \
      > "$LOG_ROOT/${method}_s${seed}.log" 2>&1
    echo "=== done method=$method seed=$seed wall_s=$(( $(date +%s) - start ))"
  done
done
