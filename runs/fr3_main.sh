#!/usr/bin/env bash
# Phase 2 main comparison on the setup that learned (fr3_tanh_long): UDR and RSDR x 3 seeds,
# same task/flags/log root as the NoDR runs in runs/fr3_tanh_long (which are the NoDR arm).
# Starts after those NoDR runs exit (explicit PIDs).
cd /home/sonic/tjrjcf410/rsdr_mjwarp
for p in 3010156 3010349 3010529; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
echo "##### $(date -Is) NoDR finished, starting UDR/RSDR"
scripts/mps.sh start
TASK=Rsdr-FR3-PickCube-IntGrip-Tanh SEEDS="0 1 2" METHODS="udr rsdr" LOG_ROOT=runs/fr3_tanh_long MPS=1 PARALLEL=6 scripts/run_mjlab_cartpole.sh --agent.algorithm.entropy-coef 0.02
echo "##### $(date -Is) main finished"
