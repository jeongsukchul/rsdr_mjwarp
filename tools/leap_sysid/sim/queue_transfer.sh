#!/usr/bin/env bash
# Run from the repository root. Simulation only, one GPU and training seed.
set -euo pipefail
seed=${1:?seed}
gpu=${2:?device}
base=${3:?output}
fit=${4:?fit.json}
mkdir -p "$base"
root="$base/s$seed"
mkdir "$root"
trap 'rc=$?; echo "$(date -Is) exit=$rc" > "$root/status"' EXIT
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MJLAB_WARP_QUIET=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
if test -d cu128; then export PYTHONPATH="$PYTHONPATH:$PWD/cu128"; fi
if test -d ref; then export RSDR_LEAP_REF="$PWD/ref"; fi
run_transfer() {
  .venv/bin/python -u tools/leap_sysid/sim/train_transfer.py "$@" --fit "$fit" --mode delta
}
echo "$(date -Is) teacher" > "$root/status"
run_transfer teacher --seed "$seed" --envs 8192 --iterations 306 --teacher --geometry t5 --spin-limit 0.5 \
  --history3 --grasp-bank runs/leap_grasp/bank.npz --result "$root/teacher" > "$root/teacher.log" 2>&1
echo "$(date -Is) evaluate" > "$root/status"
teacher="$root/teacher/model_305.pt"
run_transfer test --checkpoint "$teacher" --result "$root/cube.json" --eval-size 1024 > "$root/cube.log" 2>&1
# Avoid distilling a teacher that never rotates the cube.
if .venv/bin/python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["survive_and_one_turn"] <= 0)' "$root/cube.json"; then
  echo "$(date -Is) student" > "$root/status"
  run_transfer student --checkpoint "$teacher" --result "$root/student" --envs 2048 --steps 12000 \
    --seed "$seed" > "$root/student.log" 2>&1
  echo "$(date -Is) attempts" > "$root/status"
  run_transfer attempts --checkpoint "$root/student/student_12000.pt" --result "$root/attempts.json" \
    --eval-size 1024 > "$root/attempts.log" 2>&1
else
  echo "No full turn at 25s" > "$root/not_distilled"
fi
