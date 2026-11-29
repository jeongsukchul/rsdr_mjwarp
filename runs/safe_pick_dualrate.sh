#!/usr/bin/env bash
# (d'') = (d') with the sampler cost divided by each trajectory's length (sampler_score
# cost_rate): raw episode cost / steps since reset, budget 6 / 300 per step, then the same
# normalization (rate / budget rate, 1 = at budget), beta_0 -6, relative band 0.5, lr 0.1.
# Equal to (d') for full 300-step episodes; differs for early-terminated ones
# (cube_out_of_bounds: mean episode length 206 at iteration 8, 300 from ~500 on).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
A="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -6 --agent.rsdr.cost-dual-lr 0.1 --agent.rsdr.cost-violation-clip 0.5"
TASK=Rsdr-FR3-SafePickCube SEEDS="0 1 2" METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_rate MPS=1 PARALLEL=3 scripts/run_mjlab_cartpole.sh $A
echo "##### $(date -Is) safe pick dualrate finished"
