#!/usr/bin/env bash
# (d') dual-beta cost GMMVI on the normalized cost C / budget (budget 6 -> 1), RSDR sign
# (beta_0 = -6 on J = -C/6: the same initial target as (d)'s +1 on C), relative violation
# band +-0.5, log dual lr 0.1 (replay of (d)'s logged costs: violation clipped 10-19% of
# updates vs 67-81% with clip 0.05; beta range ~0.3-1.3x). Seed 0 now, seeds 1, 2 after the
# matched-budget baselines (GPU at ~96%).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
A="--agent.rsdr.sampler-score cost_raw --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -6 --agent.rsdr.cost-dual-lr 0.1 --agent.rsdr.cost-violation-clip 0.5"
TASK=Rsdr-FR3-SafePickCube SEEDS=0 METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_norm MPS=1 $R $A &
sleep 30
while pgrep -f safe_pick_budget.sh > /dev/null; do sleep 120; done
TASK=Rsdr-FR3-SafePickCube SEEDS="1 2" METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_norm MPS=1 PARALLEL=2 $R $A &
wait
echo "##### $(date -Is) safe pick dualnorm finished"
