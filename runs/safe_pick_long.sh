#!/usr/bin/env bash
# Longer training (5000 iterations instead of 2000): does the corner success of reward-score
# RSDR under PPO-Lag keep rising, and does UDR catch up? Original PPO-Lag, budgets (5, 1).
#   udr -> lag_udr_long, rsdr -> lag_rsdr_rewardscore_long  (all six at once, MPS)
cd /home/sonic/tjrjcf410/rsdr_mjwarp
scripts/mps.sh start
R=scripts/run_mjlab_cartpole.sh
for job in ${JOBS:-rsdr:0 udr:0 rsdr:1 udr:1 rsdr:2 udr:2}; do
  m=${job%:*}; seed=${job#*:}
  case $m in udr) dir=lag_udr_long ;; rsdr) dir=lag_rsdr_rewardscore_long ;; esac
  TASK=Rsdr-FR3-SafePickCube SEEDS=$seed METHODS=$m LOG_ROOT=runs/safe_pick_main/$dir MPS=1 PARALLEL=1 $R --agent.max-iterations 5000 &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick long finished"
