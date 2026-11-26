#!/usr/bin/env bash
# Training throughput with N concurrent runs, with and without MPS (parity task, RSDR,
# short budget, no evaluation). Prints the median iteration time of every run.
#
#   scripts/bench_concurrency.sh            # N = 1 2 3 4, plain and MPS
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
OUT=${OUT:-runs/bench_concurrency}
ITERS=${ITERS:-25}
NS=${NS:-"1 2 3 4"}
MODES=${MODES:-"plain mps"}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=0 MJLAB_WARP_QUIET=1 PYTHONUNBUFFERED=1
median_iter() {
  python3 - "$1" <<'PY'
import re, statistics, sys
t = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1]).read())
it = [float(x) for x in re.findall(r"Iteration time: ([\d.]+)s", t)][5:]  # skip warm-up
print(f"{statistics.median(it):.3f}" if it else "nan")
PY
}
for mode in $MODES; do
  if [ "$mode" = mps ]; then
    scripts/mps.sh start
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/rsdr-mps-$USER/pipe
  else
    unset CUDA_MPS_PIPE_DIRECTORY
  fi
  for n in $NS; do
    pids=()
    start=$(date +%s)
    for i in $(seq 1 "$n"); do
      env -u PYTHONPATH .venv/bin/train Rsdr-Cartpole-Swingup-Parity --log-root "$OUT/$mode" \
        --agent.seed "$i" --agent.max-iterations "$ITERS" --agent.rsdr.eval-interval 0 \
        --agent.run-name "n${n}_r${i}" > "$OUT/${mode}_n${n}_r${i}.log" 2>&1 &
      pids+=($!)
    done
    wait "${pids[@]}"
    wall=$(( $(date +%s) - start ))
    its=""
    for i in $(seq 1 "$n"); do its+="$(median_iter "$OUT/${mode}_n${n}_r${i}.log") "; done
    echo "mode=$mode n=$n wall_s=$wall median_iter_s=[ $its]"
  done
  [ "$mode" = mps ] && scripts/mps.sh stop
done
