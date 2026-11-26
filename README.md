# rsdr_mjwarp

Risk-Sensitive Domain Randomization (RSDR) as an add-on for mjlab (MuJoCo Warp) + RSL-RL.
mjlab, MuJoCo Warp and RSL-RL are pinned dependencies and are not modified; RSDR is
attached through mjlab's task entry point, extra event/observation terms, an env wrapper
and a runner subclass. Plan and decisions: `docs/PLAN.md`; reports: `docs/reports/`.

## Setup
```bash
~/.local/bin/uv sync --all-groups      # .venv from uv.lock (torch 2.14.1+cu126, warp-lang 1.17.0)
```
This machine's login shell puts ROS on `PYTHONPATH`; run project commands with
`env -u PYTHONPATH` and select the RTX 3090 with `CUDA_VISIBLE_DEVICES=0`.

## Layout
| path | content |
|---|---|
| `src/rsdr_mjwarp/samplers/gmmvi/` | PyTorch port of the RSDR GMMVI sampler (MORE, trust region, tanh box) |
| `src/rsdr_mjwarp/samplers/base.py` | risk-sensitive GMMVI (log target beta * J), uniform (UDR), nominal (no DR) |
| `src/rsdr_mjwarp/attach/` | terms added to an mjlab env cfg, per-world field / gravity expansion, xi state, adapters |
| `src/rsdr_mjwarp/rl/` | `RsdrVecEnv` (reward normalization, xi schedules), `RsdrRunner`, `RsdrCfg` |
| `src/rsdr_mjwarp/evaluation/` | reference 64x64 grid, statistics, `GridEvaluator` ([seed, xi] returns) |
| `src/rsdr_mjwarp/tasks/` | `Rsdr-Cartpole-Swingup`, `Rsdr-Cartpole-Swingup-Parity` (registered for mjlab's CLI) |
| `tools/jax_reference/` | fixtures and baselines from the original JAX repository (read-only) |

## Training (mjlab's own CLI)
```bash
CUDA_VISIBLE_DEVICES=0 env -u PYTHONPATH .venv/bin/train Rsdr-Cartpole-Swingup-Parity \
  --agent.seed 0 --agent.rsdr.sampler gmmvi --agent.rsdr.beta -10 --agent.run-name rsdr_s0
# UDR / no DR: --agent.rsdr.sampler uniform | nominal
# set_const on xi writes: --agent.rsdr.set-const-mode consistent
SEEDS="0 1 2" scripts/run_mjlab_cartpole.sh           # NoDR / UDR / RSDR, parity task
```
Grid evaluations go to `<run>/eval/eval_<iteration>.npz` (`returns` [eval seed, xi], `grid`,
`sampler_log_density`) and `<run>/eval/summary.jsonl`.

## JAX reference
```bash
SEEDS="0 1 2" tools/jax_reference/run_cartpole_baselines.sh    # outputs under runs/jax_reference
.venv/bin/python scripts/compare_cartpole.py --jax-root runs/jax_reference --mjlab-root runs/mjlab
```

## Tests
```bash
env -u PYTHONPATH .venv/bin/python -m pytest tests/unit                     # CPU (add -m "not slow" to skip toy runs)
CUDA_VISIBLE_DEVICES=0 env -u PYTHONPATH .venv/bin/python -m pytest tests/gpu
```
