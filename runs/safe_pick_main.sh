#!/usr/bin/env bash
# Phase 3 main: SafePickCube, 3 seeds x 2000 iterations, PPO-Lagrangian (lambda lr 0.01).
#   lag_udr            UDR
#   lag_rsdr_lagscore  RSDR (beta -10), sampler score (b) J_r - lambda J_c
#   lag_rsdr_costscore RSDR (beta -10), sampler score (c) cost
#   lag_rsdr_dualcost  gym-f1 dual-beta cost GMMVI (beta = 1/lambda_c, EMA vs PPO-Lag budget)
# CaT dropped: no grasping by iteration 1000 in the gate pilot. 5 runs at a time
# (one run ~3.2 GB; the dualcost pilot still runs at launch).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
P=runs/safe_pick_main
T=Rsdr-FR3-SafePickCube
for s in 0 1 2; do
  for c in lag_udr lag_rsdr_lagscore lag_rsdr_costscore lag_rsdr_dualcost; do
    while [ "$(jobs -rp | wc -l)" -ge 5 ]; do wait -n || true; done
    case $c in
      lag_udr) TASK=$T SEEDS=$s METHODS=udr LOG_ROOT=$P/$c MPS=1 $R & ;;
      lag_rsdr_lagscore) TASK=$T SEEDS=$s METHODS=rsdr LOG_ROOT=$P/$c MPS=1 $R --agent.rsdr.sampler-score lagrangian & ;;
      lag_rsdr_costscore) TASK=$T SEEDS=$s METHODS=rsdr LOG_ROOT=$P/$c MPS=1 $R --agent.rsdr.sampler-score cost & ;;
      lag_rsdr_dualcost) TASK=$T SEEDS=$s METHODS=rsdrcost LOG_ROOT=$P/$c MPS=1 $R --agent.rsdr.sampler-score cost_raw & ;;
    esac
    sleep 20
  done
done
wait
echo "##### $(date -Is) safe pick main finished"
