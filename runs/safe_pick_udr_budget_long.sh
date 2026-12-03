#!/usr/bin/env bash
# UDR + PPO-Lag budget sweep at 5000 iterations (drop budget 2.5 / 3.5; budget 5 is
# lag_udr_long). Gives the long-training UDR return-cost frontier, so that the 5000-iteration
# RSDR arms (phase3_safe.md 10.9) are judged against a frontier measured at the same length
# instead of the 2000-iteration slope shifted through lag_udr_long. Eval budgets stay (5, 1).
#   -> runs/safe_pick_main/lag_udr_b{2.5,3.5}_long   (six runs at once, MPS)
# Run on a second machine: set RSDR_MENAGERIE_DIR to a mujoco_menagerie checkout at 14ceccf.
cd "$(dirname "$0")/.."
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
for job in ${JOBS:-2.5:0 3.5:0 2.5:1 3.5:1 2.5:2 3.5:2}; do
  b=${job%:*}; seed=${job#*:}
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=udr LOG_ROOT=runs/safe_pick_main/lag_udr_b${b}_long MPS=1 PARALLEL=1 \
    $R --agent.algorithm.cost-limits "($b, 1.0)" --agent.max-iterations 5000 &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick udr budget long finished"
