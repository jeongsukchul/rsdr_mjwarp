#!/usr/bin/env bash
# Delayed cost-GMMVI start: uniform DR until the training episodes' success rate reaches
# 0.05 (grasping has started; before that the cost is table-pressing exploration noise,
# not a property of xi), then (d'') = dual-beta cost GMMVI on the normalized cost rate.
#   late    original PPO-Lag + (d'')  -> lag_rsdr_dualcost_rate_late   (vs lag_rsdr_dualcost_rate, UDR frontier)
#   g_late  gym-f1 PPO-Lag (G) + (d'') -> lag_rsdr_dualcost_rate_g_late (vs lag_rsdr_dualcost_rate_g, lag_udr_g)
# Jobs start as GPU slots free up (at most 3 trainings at once).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
G="--agent.algorithm.cost-adv-normalization standard --agent.algorithm.cost-adv-std-floor 0.001 --agent.algorithm.lagrangian-objective-normalization False --agent.algorithm.lagrangian-cost-ema-decay 0.5 --agent.algorithm.lagrangian-lr 0.1 --agent.algorithm.lagrangian-init 2.0 --agent.algorithm.lagrangian-min-episodes 384 --agent.algorithm.cost-gamma 0.9999 --agent.algorithm.cost-bootstrap-time-outs False --agent.algorithm.lagrangian-violation-clip 1.0"
D="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -6 --agent.rsdr.cost-dual-lr 0.1 --agent.rsdr.cost-violation-clip 0.5"
L="--agent.rsdr.sampler-start-success 0.05"
running() { pgrep -fc "^/home/sonic/tjrjcf410/rsdr_mjwarp/.venv/bin/python .venv/bin/train Rsdr-FR3-SafePickCube"; }
for job in ${JOBS:-late:0 late:1 late:2 g_late:0 g_late:1 g_late:2}; do
  arm=${job%:*}; seed=${job#*:}
  case $arm in
    late) A="$D $L"; LR=lag_rsdr_dualcost_rate_late ;;
    g_late) A="$G $D $L"; LR=lag_rsdr_dualcost_rate_g_late ;;
  esac
  while [ "$(running)" -ge 3 ]; do sleep 120; done
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=rsdrcost LOG_ROOT=runs/safe_pick_main/$LR MPS=1 PARALLEL=1 $R $A &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick late finished"
