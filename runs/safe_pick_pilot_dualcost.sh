#!/usr/bin/env bash
# Fifth SafePickCube gate-pilot arm: PPO-Lagrangian + gym-f1 dual-beta cost GMMVI (seed 0).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
TASK=Rsdr-FR3-SafePickCube SEEDS=0 METHODS=rsdrcost LOG_ROOT=runs/safe_pick_pilots/lag_rsdr_dualcost MPS=1 \
  scripts/run_mjlab_cartpole.sh --agent.max-iterations 1000 --agent.rsdr.sampler-score cost_raw
echo "##### $(date -Is) dualcost pilot finished"
