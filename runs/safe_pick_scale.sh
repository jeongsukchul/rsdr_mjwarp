#!/usr/bin/env bash
# gym-f1-style cost sampler strength: the score scale sets the magnitude (log target
# = beta * scale * C~, normalized cost rate), beta starts at -1 and the budget dual only
# modulates it slowly in both directions (their lr 0.05, clip 0.05 -> <= +-0.25% per
# update; lambda bounds 1e-3..1e3). (G) PPO-Lag + (d'') + late start.
#   s1 / s2 -> lag_rsdr_dualcost_rate_g_late_s{1,2}
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
G="--agent.algorithm.cost-adv-normalization standard --agent.algorithm.cost-adv-std-floor 0.001 --agent.algorithm.lagrangian-objective-normalization False --agent.algorithm.lagrangian-cost-ema-decay 0.5 --agent.algorithm.lagrangian-lr 0.1 --agent.algorithm.lagrangian-init 2.0 --agent.algorithm.lagrangian-min-episodes 384 --agent.algorithm.cost-gamma 0.9999 --agent.algorithm.cost-bootstrap-time-outs False --agent.algorithm.lagrangian-violation-clip 1.0"
D="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -1 --agent.rsdr.cost-dual-lr 0.05 --agent.rsdr.cost-violation-clip 0.05"
L="--agent.rsdr.sampler-start-success 0.05"
running() { pgrep -fc "^/home/sonic/tjrjcf410/rsdr_mjwarp/.venv/bin/python .venv/bin/train Rsdr-FR3-SafePickCube"; }
for job in ${JOBS:-1:0 2:0 1:1 2:1 1:2 2:2}; do
  s=${job%:*}; seed=${job#*:}
  A="$G $D $L --agent.rsdr.cost-score-scale $s"
  while [ "$(running)" -ge 3 ]; do sleep 120; done
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_rate_g_late_s$s MPS=1 PARALLEL=1 $R $A &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick scale finished"
