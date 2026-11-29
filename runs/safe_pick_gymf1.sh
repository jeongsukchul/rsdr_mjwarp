#!/usr/bin/env bash
# (G) gym-f1 PPO-Lag (configs/base.yaml): cost advantages standardized (std floor 1e-3), no
# 1 + lambda division, lambda on an EMA (0.5) of the finished-episode cost, lr 0.1, init 2,
# >= 384 finished episodes per lambda step, cost gamma 0.9999 without time-out bootstrap.
# Deviation: |J_c - d| clipped to 1 per lambda step (gym-f1's cost is one 0/1 collision per
# episode, here violating steps). Verbatim (no clip) failed: the untrained policy's table
# pressing (~99 steps) put lambda_table_force at 9-16 after the first steps, it decays by at
# most lr * d = 0.1 per step (every ~12 iterations), and the standardized cost advantage of
# the then-rare violations dominated: success 0 at 500-750 vs 0.4 (runs/safe_pick_gymf1_verbatim_failed.out).
# (X) = (G) with the xi-wise multiplier lambda_k(xi) (one constraint per xi).
# Samplers: UDR, and (d'') length-normalized dual-beta cost GMMVI.
# ARMS="g_udr g_rate x_udr x_rate" SEEDS="0 1 2" runs/safe_pick_gymf1.sh
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
T=Rsdr-FR3-SafePickCube
G="--agent.algorithm.cost-adv-normalization standard --agent.algorithm.cost-adv-std-floor 0.001 --agent.algorithm.lagrangian-objective-normalization False --agent.algorithm.lagrangian-cost-ema-decay 0.5 --agent.algorithm.lagrangian-lr 0.1 --agent.algorithm.lagrangian-init 2.0 --agent.algorithm.lagrangian-min-episodes 384 --agent.algorithm.cost-gamma 0.9999 --agent.algorithm.cost-bootstrap-time-outs False --agent.algorithm.lagrangian-violation-clip 1.0"
D="--agent.rsdr.sampler-score cost_rate --agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -6 --agent.rsdr.cost-dual-lr 0.1 --agent.rsdr.cost-violation-clip 0.5"
X="--agent.algorithm.lagrangian-xi True"
for arm in ${ARMS:-g_udr g_rate x_udr x_rate}; do
  case $arm in
    g_udr) M=udr; A="$G"; L=lag_udr_g ;;
    g_rate) M=rsdrcost; A="$G $D"; L=lag_rsdr_dualcost_rate_g ;;
    x_udr) M=udr; A="$G $X"; L=lag_udr_xi ;;
    x_rate) M=rsdrcost; A="$G $D $X"; L=lag_rsdr_dualcost_rate_xi ;;
  esac
  TASK=$T SEEDS="${SEEDS:-0 1 2}" METHODS=$M LOG_ROOT=runs/safe_pick_main/$L MPS=1 PARALLEL=${PARALLEL:-3} $R $A &
  sleep 60
  while [ "$(pgrep -fc 'bin/train Rsdr-FR3-SafePickCube')" -ge "${PARALLEL:-3}" ]; do sleep 60; done
done
wait
echo "##### $(date -Is) safe pick gymf1 ${ARMS:-all} finished"
