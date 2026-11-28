#!/usr/bin/env bash
# Phase 3 pilots: SafeReach, UDR seed 0, 600 iterations, PPO-Lagrangian / CaT / unconstrained PPO.
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
for task in Rsdr-FR3-SafeReach Rsdr-FR3-SafeReach-CaT Rsdr-FR3-SafeReach-PPO; do
  TASK=$task SEEDS=0 METHODS=udr LOG_ROOT=runs/safe_pilots/${task#Rsdr-FR3-} MPS=1 PARALLEL=1 scripts/run_mjlab_cartpole.sh &
  sleep 20
done
wait
echo "##### $(date -Is) safe pilots finished"
