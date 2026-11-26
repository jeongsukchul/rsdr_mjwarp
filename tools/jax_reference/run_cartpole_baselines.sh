#!/usr/bin/env bash
# Original JAX RSDR Cartpole runs (ppo_nodr / ppo / gmmppo beta=-10), launched from this
# project so that all outputs (logs/, outputs/) land under $OUT. The reference repository
# is only imported (PYTHONPATH) and bytecode writing is disabled.
#
#   SEEDS="0 1 2" tools/jax_reference/run_cartpole_baselines.sh              # full budget
#   SEEDS=0 POLICIES=gmmppo OUT=runs/jax_smoke tools/jax_reference/run_cartpole_baselines.sh num_timesteps=10000000 num_evals=2
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REF=${REF:-/home/sonic/tjrjcf410/rsdr_mujoco-panda-jax-reference}
PY=${PY:-/home/sonic/anaconda3/envs/rsdr-env/bin/python}
OUT=${OUT:-$ROOT/runs/jax_reference}
SEEDS=${SEEDS:-"0 1 2"}
POLICIES=${POLICIES:-"ppo_nodr ppo gmmppo"}
mkdir -p "$OUT"
cd "$OUT"
export CUDA_VISIBLE_DEVICES=0  # the reference code needs exactly one visible GPU (a T400 is also installed)
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REF" XLA_PYTHON_CLIENT_PREALLOCATE=false
# The login shell puts /usr/local/cuda-12.8 (and ROS / cuda-11.3) libraries first, which
# shadows the CUDA wheels JAX was installed with (cuSPARSE fails to load).
unset LD_LIBRARY_PATH
git -C "$REF" rev-parse HEAD > "$OUT/reference_commit.txt"
for seed in $SEEDS; do
  for policy in $POLICIES; do
    extra=()
    [ "$policy" = gmmppo ] && extra=(beta=-10)
    echo "=== $(date -Is) seed=$seed policy=$policy ${extra[*]} $*"
    start=$(date +%s)
    # A run can fail at its very end (brax asserts the final state is finite/replicated,
    # e.g. after a value-loss blow-up) after all evaluations were saved; keep going.
    status=0
    "$PY" -m learning.run task=CartpoleSwingup policy="$policy" "${extra[@]}" seed="$seed" \
      use_wandb=false save_video=false eval_grid_size_2d=64 "$@" || status=$?
    echo "=== done seed=$seed policy=$policy wall_s=$(( $(date +%s) - start )) exit=$status"
  done
done
