# RSDR on mjlab + MuJoCo Warp + RSL-RL — plan (approved 2026-11-26)

## Principles
- mjlab (git `d872bfd`), MuJoCo Warp 4.0.1 and RSL-RL 5.5.2 are pinned dependencies and are
  never modified, vendored or monkey-patched. RSDR is attached from outside only:
  cfg composition, extra event/observation terms, an env wrapper, a thin runner subclass.
- The original JAX repository (`rsdr_mujoco`) is read-only. Reference runs use the clean
  worktree `rsdr_mujoco-panda-jax-reference` (Cartpole code identical to 544f9ff) in conda
  env `rsdr-env`, writing outputs under this project.
- Phase-gated: Cartpole RSDR validation -> FR3 + Franka Hand -> Safe-RSDR.

## Decisions (user, 2026-11-26)
- JAX comparison on Cartpole uses JAX-compatible semantics: xi resampled every training
  iteration for all envs (mid-episode, no reset) and no set_const (`jax_compat`); the
  set_const-consistent variant is compared separately with 3 seeds.
- 3 training seeds first, 10 after review.
- Toolchain: uv + project `.venv` + `uv.lock`; torch 2.14.1+cu126, warp-lang 1.17.0
  (driver 570 cannot run CUDA 13 wheels).
- Before using GMMVI, verify reward normalization on the mjlab env (J must be the
  reference's per-step raw reward mean in [0, 1]; mjlab scales rewards by dt).

## Reference semantics kept (JAX, 544f9ff)
- xi: one per env, redrawn every iteration (1024 envs x 960 steps), mid-episode.
- J~(xi): mean of max(raw reward, 0) over that env's 960 steps (stochastic policy,
  before the PPO update); log target = beta * J~; one GMMVI update per iteration.
- GMMVI: 20 components, full covariance, tanh box bijector, MORE, trust-region components
  with improvement-based KL bounds, weight stepsize 1, float32.
- Critic: actor obs (11) + pole mass, inertia(3), gravity z (raw) = 16; running mean/std.
- Evaluation: 64x64 cell-centred grid, 10 seeds per xi, deterministic policy; per-xi mean
  over seeds first, then mean / CVaR10 (floor(0.1 N) worst) / min. Save [seed, xi] arrays.
- Not reproduced (documented): Brax auto-reset reusing the first reset state; random xi in
  the reset-time privileged observation; qvel history carried across episodes.

## Phase 0 — environment and alignment
1. Project, pinned deps, lock file; record versions and GPU.
2. Runtime checks of the mjlab / MJWarp facts (kept as tests).
3. Tasks `Rsdr-Cartpole-Swingup` (mjlab cfg unchanged + RSDR terms) and
   `Rsdr-Cartpole-Swingup-Parity` (cfg values aligned with the reference); random-action
   rollouts with 1 and 256 worlds; steady-state FPS and total wall-clock.
4. Physics comparison vs JAX (MJX-warp, MJX-jax) from identical states and actions:
   open-loop divergence and one-step error, several xi, slider-limit hits, set_const on/off.
5. JAX reference smoke run.

## Phase 1 — Cartpole RSDR validation
- A. GMMVI port + tests (component unit tests, JAX single-step and replay parity, toy
  convergence on ring/cos targets with beta in {-10, 0, +1}).
- B. JAX baselines ppo_nodr / ppo / gmmppo (beta = -10): reduced budget, then 414 iterations.
- C. mjlab port: adapter, terms, RsdrVecEnv, RsdrRunner, evaluator.
- D. Comparison: UDR parity, then RSDR parity, then success criteria (RSDR beats UDR on
  CVaR10 and min, worst region improves, sampler mass moves there). Tolerances are set
  from the measured JAX seed spread.

## Phase 2 / 3 (after Phase 1)
- FR3: compose mjlab Lift-Cube (Yam) cfg with an FR3 + Franka Hand entity; per-episode xi;
  slow/fast split; batched set_const; benchmark matrix A-E.
- Safe: CostManager as an extra manager; CaT as an env-side termination term; PPO-Lagrangian
  as a PPO subclass selected through `class_name` (RSL-RL source untouched).
