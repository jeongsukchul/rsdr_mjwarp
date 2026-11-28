#!/usr/bin/env bash
# Phase 2 set_const check: UDR and RSDR x 3 seeds with set_const_mode jax_compat (no
# set_const after mass changes, as the JAX reference), otherwise identical to runs/fr3_tanh_long
# (which used consistent). Starts after the benchmark (pid 3071822) exits.
cd /home/sonic/tjrjcf410/rsdr_mjwarp
while kill -0 3071822 2>/dev/null; do sleep 60; done
scripts/mps.sh start
TASK=Rsdr-FR3-PickCube-IntGrip-Tanh SEEDS="0 1 2" METHODS="udr rsdr" LOG_ROOT=runs/fr3_tanh_compat MPS=1 PARALLEL=6 scripts/run_mjlab_cartpole.sh --agent.algorithm.entropy-coef 0.02 --agent.rsdr.set-const-mode jax_compat
echo "##### $(date -Is) compat finished"
