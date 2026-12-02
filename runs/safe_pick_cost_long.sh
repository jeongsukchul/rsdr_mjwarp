#!/usr/bin/env bash
# Longer training (5000 iterations) for the gym-f1-style cost sampler (Safe-RSDR, §10.7 scale
# sweep): original PPO-Lag + (d'') cost-rate score + late start, beta -1, budget dual lr 0.05 /
# clip 0.05, score scale 1 and 6. With 2.5x more sampler updates the beta dual can move further.
# Control: lag_udr_long (runs/safe_pick_long.sh). Starts after safe_pick_long finished.
#   s1 -> lag_rsdr_dualcost_rate_late_s1_long, s6 -> lag_rsdr_dualcost_rate_late_s6_long
cd /home/sonic/tjrjcf410/rsdr_mjwarp
until grep -q "safe pick long finished" runs/safe_pick_long.log 2>/dev/null; do sleep 300; done
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
D="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -1 --agent.rsdr.cost-dual-lr 0.05 --agent.rsdr.cost-violation-clip 0.05"
L="--agent.rsdr.sampler-start-success 0.05"
for job in ${JOBS:-1:0 6:0 1:1 6:1 1:2 6:2}; do
  s=${job%:*}; seed=${job#*:}
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_rate_late_s${s}_long MPS=1 PARALLEL=1 \
    $R $D $L --agent.rsdr.cost-score-scale $s --agent.max-iterations 5000 &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick cost long finished"
