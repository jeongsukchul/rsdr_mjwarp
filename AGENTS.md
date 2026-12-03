# AGENTS.md: rsdr_mjwarp

Guide for coding agents (Codex, Claude Code, ...) continuing work in this repository.
**Read `HANDOFF.local.md` first when it exists.** It is untracked and machine-specific: running
experiments, servers, and the next steps.

## What this is
RSDR (Risk-Sensitive Domain Randomization) ported from the JAX/MJX original to PyTorch on
mjlab + MuJoCo Warp + RSL-RL. Branch `rsdr-torch`. The work is phase-gated:
- Phase 1: Cartpole.
- Phase 2: FR3 + Franka Hand PickCube.
- Phase 3: Safe-RSDR, PPO-Lagrangian on FR3 SafePickCube.

The plan is in `docs/PLAN.md`. Reports are in `docs/reports/phase*.md`, written in Korean.

## Hard rules
- **Minimal-invasive.** Leave the mjlab environments and the RSL-RL algorithms as they are.
  RSDR is an add-on layer (`src/rsdr_mjwarp/`: samplers, vecenv wrapper, runner, tasks). Do not
  patch mjlab or rsl_rl. Change existing code as little as possible.
- **The repository is public.** Never commit passwords, keys, tokens, e-mail addresses, or
  server addresses. Keep those in `HANDOFF.local.md`, which is excluded via
  `.git/info/exclude`.
- **Experiments use 3 training seeds.** Compare against UDR at the same training length.
  Report ± as seed standard deviation, not as a confidence interval.
- **Reports.** Write them in Korean, concise. Every number must trace back to a script and a
  json file in `docs/reports/`.
- **`runs/` is gitignored.** Launch scripts in `runs/*.sh` are force-added (`git add -f`).
- **Commit messages.** End them with the co-author line the user's tooling asks for.

## Toolchain (pinned; see `pyproject.toml`)
- **Environment:** `uv sync` creates `.venv`.
  - torch 2.14.1+cu126
  - warp-lang 1.17.0 (CUDA 12 build)
  - mjlab at git commit d872bfd
  - mujoco-warp 4.0.1
- **Driver:** NVIDIA 570 or newer.
- **FR3 model:** needs `mujoco_menagerie` at commit 14ceccf. Set `RSDR_MENAGERIE_DIR` when it
  is not at the default path in `src/rsdr_mjwarp/assets/fr3_hand.py`.
- **Several runs on one GPU:** start CUDA MPS with `scripts/mps.sh start`, then
  `MPS=1 PARALLEL=n scripts/run_mjlab_cartpole.sh` (the launcher for every task, despite the
  name).
- **Resources per FR3 run (4096 envs):** 1 CPU core, about 2.7 GB RAM, about 2.6 GB GPU memory.
  Six runs per RTX 3090 under MPS: 2000 iterations take about 6 h, 5000 about 16 h.
- **Tests:** `.venv/bin/pytest tests/unit -q`. There are 55 tests; they run on CPU or GPU.

## Analysis scripts (SafePickCube)
- `scripts/safe_pick_trend.py <configs>`: per-checkpoint success, corner success, return, and
  drop CVaR.
- `scripts/compare_safe.py --final-iter N --reference <udr config> --out docs/reports/<x>.json`:
  final metrics and cost tables. Configs are listed in the `CONFIGS` tuple.
- `scripts/safe_pick_frontier_resid.py`: residuals against the UDR return-cost frontier
  (phase3_safe.md §10.9).
- `scripts/safe_pick_qeval.py`: metrics under each RSDR run's own final q.
- Run outputs: `runs/safe_pick_main/<config>/<date>_<method>_s<seed>/`, containing
  `eval/eval_<iter>.npz` (Sobol ξ 1024 × 4 eval seeds) and TensorBoard events.
