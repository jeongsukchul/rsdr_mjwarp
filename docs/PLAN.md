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

## Phase 2 — FR3 + Franka Hand (started 2026-11-27; user: "proceed with the proposals")
Decisions:
- Phase 1 passed (RSDR effect reproduced); the UDR-min gap is checked in parallel with a
  config-only policy distribution ablation (HetStd / Beta, UDR x 3 seeds).
- Model: FR3 v1 (Menagerie `franka_fr3`, commit 14ceccf; v2 is not available locally)
  + `franka_emika_panda/hand.xml`, composed in memory with MjSpec (no copied assets).
  Collision as Menagerie MJX Panda (the reference's model): arm meshes off, hand capsule
  vs floor, 5 pad boxes per finger with priority 1 (pad friction governs the contact).
  Gripper: joint position actuator on finger_joint1 (MJX Panda gains), equality-coupled.
- set_const: `consistent` by default (contact makes derived constants matter);
  `jax_compat` kept for comparison. set_const runs only when a slow (mass) xi changes.
- Tasks: `Rsdr-FR3-PickCube` = mjlab lift-cube cfg with the FR3 entity (staged reward,
  lifting command, joint-position action); `Rsdr-FR3-Reach` as the first sanity task.
  Episodes end on time-out only (10 s), one cube pose/target per episode, so resets are
  synchronized and set_const runs once per episode boundary (work order 6.3).
- xi (4-D, ranges of the JAX PandaPickCube dr_range, one scalar per group): cube mass x
  [0.5, 6] (slow, inertia scaled too), pad friction [0.5, 1.25] (both pads), joint damping
  x [0.9, 1.1], arm kp x [0.9, 1.1]. Optional per-link mass groups. Name-based indices;
  regression tests for both reference bugs.
- Sampler score: J = episode mean of max(raw reward, 0) / 3 (pick reward <= 3 per step), so
  beta = -10 keeps the reference meaning. Per-episode updates with 4096 episodes; episodes
  from the previous sampler state are used with exact importance weights (lag 1).
- Evaluation: 1024 scrambled-Sobol xi x 4 seeds (2-D grids do not extend to 4-D); return
  mean / CVaR10 / min and success rate (cube within 5 cm of the target at any step).
- PPO: mjlab's Yam lift-cube settings (4096 envs, 24 steps, adaptive lr), 3000 iterations.
Steps: asset + tasks + adapter tests -> NoDR pilot -> NoDR/UDR/RSDR x 3 seeds
(MPS, 2 concurrent) -> benchmark matrix A-E on a free GPU -> report.

## Phase 3 (after Phase 2)
- Safe: CostManager as an extra manager; CaT as an env-side termination term; PPO-Lagrangian
  as a PPO subclass selected through `class_name` (RSL-RL source untouched).
