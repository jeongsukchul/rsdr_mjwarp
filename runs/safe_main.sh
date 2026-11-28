#!/usr/bin/env bash
# Phase 3 main: SafeReach (torque-limited FR3), 3 seeds, 1000 iterations.
#   lag_udr            UDR + PPO-Lagrangian (work order baseline)
#   lag_rsdr_lagscore  RSDR (beta -10) + PPO-Lagrangian, sampler score (b) J_r - lambda J_c
#   lag_rsdr_costscore RSDR (beta -10) + PPO-Lagrangian, sampler score (c) cost
#   cat_udr, ppo_udr   UDR + CaT, UDR + unconstrained PPO (references)
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
TASK=Rsdr-FR3-SafeReach SEEDS="0 1 2" METHODS=udr LOG_ROOT=runs/safe_main/lag_udr MPS=1 $R &
sleep 20
TASK=Rsdr-FR3-SafeReach SEEDS="0 1 2" METHODS=rsdr LOG_ROOT=runs/safe_main/lag_rsdr_lagscore MPS=1 $R --agent.rsdr.sampler-score lagrangian &
sleep 20
TASK=Rsdr-FR3-SafeReach SEEDS="0 1 2" METHODS=rsdr LOG_ROOT=runs/safe_main/lag_rsdr_costscore MPS=1 $R --agent.rsdr.sampler-score cost &
sleep 20
TASK=Rsdr-FR3-SafeReach-CaT SEEDS="0 1 2" METHODS=udr LOG_ROOT=runs/safe_main/cat_udr MPS=1 $R &
sleep 20
TASK=Rsdr-FR3-SafeReach-PPO SEEDS="0 1 2" METHODS=udr LOG_ROOT=runs/safe_main/ppo_udr MPS=1 $R &
wait
echo "##### $(date -Is) safe main finished"
