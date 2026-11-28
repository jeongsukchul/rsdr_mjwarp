#!/usr/bin/env bash
# The ppo_udr group of runs/safe_main.sh ran out of GPU memory (5 configs x 16k-world
# evaluation envs); rerun it after the other four groups, 3 seeds in parallel.
cd /home/sonic/tjrjcf410/rsdr_mjwarp
while pgrep -f "runs/safe_main.sh" > /dev/null; do sleep 60; done
TASK=Rsdr-FR3-SafeReach-PPO SEEDS="0 1 2" METHODS=udr LOG_ROOT=runs/safe_main/ppo_udr MPS=1 PARALLEL=3 scripts/run_mjlab_cartpole.sh
echo "##### $(date -Is) safe ppo finished"
