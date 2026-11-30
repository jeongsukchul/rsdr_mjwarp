#!/usr/bin/env bash
# Weaker cost sampler: |beta| <= cap via the dual floor (normalized cost: beta = -1/lambda,
# lambda >= dual_lambda_min = 1/cap; beta_init = -cap). (G) PPO-Lag + (d'') + late start,
# where beta otherwise grows to -8..-12 (lag_rsdr_dualcost_rate_g_late); from the start
# under (G) beta shrinks to ~0 by itself (cap irrelevant).
#   cap1 / cap2 / cap4 -> lag_rsdr_dualcost_rate_g_late_cap{1,2,4}
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
G="--agent.algorithm.cost-adv-normalization standard --agent.algorithm.cost-adv-std-floor 0.001 --agent.algorithm.lagrangian-objective-normalization False --agent.algorithm.lagrangian-cost-ema-decay 0.5 --agent.algorithm.lagrangian-lr 0.1 --agent.algorithm.lagrangian-init 2.0 --agent.algorithm.lagrangian-min-episodes 384 --agent.algorithm.cost-gamma 0.9999 --agent.algorithm.cost-bootstrap-time-outs False --agent.algorithm.lagrangian-violation-clip 1.0"
D="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-dual-lr 0.1 --agent.rsdr.cost-violation-clip 0.5"
L="--agent.rsdr.sampler-start-success 0.05"
running() { pgrep -fc "^/home/sonic/tjrjcf410/rsdr_mjwarp/.venv/bin/python .venv/bin/train Rsdr-FR3-SafePickCube"; }
for job in ${JOBS:-1:0 2:0 4:0 1:1 2:1 4:1 1:2 2:2 4:2}; do
  cap=${job%:*}; seed=${job#*:}
  lmin=$(python3 -c "print(1/$cap)")
  A="$G $D $L --agent.rsdr.cost-beta-init -$cap --agent.rsdr.dual-lambda-min $lmin"
  while [ "$(running)" -ge 3 ]; do sleep 120; done
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_rate_g_late_cap$cap MPS=1 PARALLEL=1 $R $A &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick betacap finished"
