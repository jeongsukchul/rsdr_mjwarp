#!/usr/bin/env bash
# Phase 3 SafePickCube gate pilot (seed 0, 1000 iterations): does grasping still emerge
# (Phase 2 UDR: success 0 at 750, 0.77 at 1000) under the constraints? lambda lr 0.05 vs
# 0.01 (the untrained policy presses on the table ~20-60 steps per episode, so lambda for
# table_force jumps to ~4 in the first two updates at 0.05).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
P=runs/safe_pick_pilots
TASK=Rsdr-FR3-SafePickCube SEEDS=0 METHODS=udr LOG_ROOT=$P/lag_udr_lr05 MPS=1 $R --agent.max-iterations 1000 &
sleep 20
TASK=Rsdr-FR3-SafePickCube SEEDS=0 METHODS=udr LOG_ROOT=$P/lag_udr_lr01 MPS=1 $R --agent.max-iterations 1000 --agent.algorithm.lagrangian-lr 0.01 &
sleep 20
TASK=Rsdr-FR3-SafePickCube-CaT SEEDS=0 METHODS=udr LOG_ROOT=$P/cat_udr MPS=1 $R --agent.max-iterations 1000 &
sleep 20
TASK=Rsdr-FR3-SafePickCube SEEDS=0 METHODS=rsdr LOG_ROOT=$P/lag_rsdr_costscore MPS=1 $R --agent.max-iterations 1000 --agent.rsdr.sampler-score cost &
wait
echo "##### $(date -Is) safe pick pilots finished"
