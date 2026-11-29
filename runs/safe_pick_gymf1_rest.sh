#!/usr/bin/env bash
# Remaining runs after the seed-0 pilots (g_udr, x_udr, g_rate s0): x_rate s0, then seeds 1
# and 2 of all four arms; at most 3 trainings on the GPU at a time.
cd /home/sonic/tjrjcf410/rsdr_mjwarp
running() { pgrep -fc "^/home/sonic/tjrjcf410/rsdr_mjwarp/.venv/bin/python .venv/bin/train Rsdr-FR3-SafePickCube"; }
for job in x_rate:0 g_udr:1 x_udr:1 g_rate:1 x_rate:1 g_udr:2 x_udr:2 g_rate:2 x_rate:2; do
  while [ "$(running)" -ge 3 ]; do sleep 120; done
  ARMS=${job%:*} SEEDS=${job#*:} PARALLEL=1 runs/safe_pick_gymf1.sh &
  sleep 120
done
wait
echo "##### $(date -Is) safe pick gymf1 rest finished"
