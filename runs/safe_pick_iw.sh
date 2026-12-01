#!/usr/bin/env bash
# Reward-score RSDR (the Phase 2 sampler: GMMVI, beta -10 on the episode reward score) with
# the original PPO-Lag, with and without the constraint under the uniform xi distribution
# (--agent.algorithm.cost-importance-weighting: J_c and cost advantages weighted by U/q,
# truncated at 10; safe/ppo.py).
#   rew   -> lag_rsdr_rewardscore      (J_c = E_q[C], control)
#   rewiw -> lag_rsdr_rewardscore_iw   (J_c = E_U[C])
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
running() { pgrep -fc "^/home/sonic/tjrjcf410/rsdr_mjwarp/.venv/bin/python .venv/bin/train Rsdr-FR3-SafePickCube"; }
for job in ${JOBS:-rewiw:0 rew:0 rewiw:1 rew:1 rewiw:2 rew:2}; do
  kind=${job%:*}; seed=${job#*:}
  case $kind in
    rew) A=""; dir=lag_rsdr_rewardscore ;;
    rewiw) A="--agent.algorithm.cost-importance-weighting True"; dir=lag_rsdr_rewardscore_iw ;;
  esac
  while [ "$(running)" -ge 3 ]; do sleep 120; done
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=rsdr LOG_ROOT=runs/safe_pick_main/$dir MPS=1 PARALLEL=1 $R $A &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick iw finished"
