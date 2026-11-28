#!/usr/bin/env bash
# Matched-budget UDR baselines for SafePickCube: the cost-score RSDR arms meet the drop
# budget 5 under their own q (training episode drop ~5) but reach 2.3 / 3.2 under uniform
# eval, i.e. a stricter effective budget. UDR + PPO-Lag with drop budget 2.5 / 3.5 gives
# the UDR return-cost frontier at those cost levels. Eval budgets stay (5, 1).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
T=Rsdr-FR3-SafePickCube
TASK=$T SEEDS="0 1 2" METHODS=udr LOG_ROOT=runs/safe_pick_main/lag_udr_b2.5 MPS=1 PARALLEL=3 $R --agent.algorithm.cost-limits '(2.5, 1.0)' &
sleep 30
TASK=$T SEEDS="0 1 2" METHODS=udr LOG_ROOT=runs/safe_pick_main/lag_udr_b3.5 MPS=1 PARALLEL=3 $R --agent.algorithm.cost-limits '(3.5, 1.0)' &
wait
echo "##### $(date -Is) safe pick budget finished"
