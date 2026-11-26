#!/usr/bin/env bash
# Phase 1 GPU queue, run sequentially (3 concurrent mjlab trainings gave the same total
# throughput as one: 20.7 s vs 7.07 s per iteration). Order gives a complete seed-0
# JAX/mjlab comparison first.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
stage() { echo "##### $(date -Is) $*"; }
stage "mjlab parity seed 0"
SEEDS=0 scripts/run_mjlab_cartpole.sh
stage "JAX reference seeds 1-2"
SEEDS=1 POLICIES="ppo gmmppo" tools/jax_reference/run_cartpole_baselines.sh >> runs/jax_reference/run.log 2>&1
SEEDS=2 tools/jax_reference/run_cartpole_baselines.sh >> runs/jax_reference/run.log 2>&1
stage "mjlab parity seeds 1-2"
SEEDS="1 2" scripts/run_mjlab_cartpole.sh
stage "mjlab parity, set_const consistent, UDR/RSDR seeds 0-2"
SEEDS="0 1 2" METHODS="udr rsdr" LOG_ROOT=runs/mjlab_consistent \
  scripts/run_mjlab_cartpole.sh --agent.rsdr.set-const-mode consistent
stage "queue finished"
