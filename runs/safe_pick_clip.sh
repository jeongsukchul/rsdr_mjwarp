#!/usr/bin/env bash
# gym-f1-style cost sampler (scale sweep setup, §10.7) + budget-based score clip: the episode
# cost score in the sampler's log target is capped at the budget (cost_score_clip 1.0), so all
# over-budget xi weigh the same and the target ratio is bounded by exp(|beta| * scale); the
# budget dual still uses the unclipped cost. Scales 6 and 12 (both collapsed without the clip),
# 3 seeds x 2000 iterations (comparable to lag_rsdr_dualcost_rate_late_s{6,12}).
# Starts after runs/safe_pick_cost_long.sh finished.
#   -> lag_rsdr_dualcost_rate_late_s{6,12}_clip
cd /home/sonic/tjrjcf410/rsdr_mjwarp
until grep -q "safe pick cost long finished" runs/safe_pick_cost_long.log 2>/dev/null; do sleep 300; done
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
D="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -1 --agent.rsdr.cost-dual-lr 0.05 --agent.rsdr.cost-violation-clip 0.05"
L="--agent.rsdr.sampler-start-success 0.05"
for job in ${JOBS:-6:0 12:0 6:1 12:1 6:2 12:2}; do
  s=${job%:*}; seed=${job#*:}
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/lag_rsdr_dualcost_rate_late_s${s}_clip MPS=1 PARALLEL=1 \
    $R $D $L --agent.rsdr.cost-score-scale $s --agent.rsdr.cost-score-clip 1.0 &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick clip finished"
