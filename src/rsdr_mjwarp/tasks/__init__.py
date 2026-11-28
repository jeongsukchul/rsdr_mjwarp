"""RSDR task registration, loaded by mjlab through the ``mjlab.tasks`` entry point.

Baselines use the same task ids with ``--agent.rsdr.sampler uniform`` (UDR) or
``--agent.rsdr.sampler nominal`` (no DR).
"""

from mjlab.tasks.registry import register_mjlab_task

from rsdr_mjwarp.rl.runner import RsdrRunner
from rsdr_mjwarp.tasks.cartpole import (
  rsdr_cartpole_parity_env_cfg,
  rsdr_cartpole_parity_runner_cfg,
  rsdr_cartpole_swingup_env_cfg,
  rsdr_cartpole_swingup_runner_cfg,
)

register_mjlab_task(
  task_id="Rsdr-Cartpole-Swingup-Parity",
  env_cfg=rsdr_cartpole_parity_env_cfg(),
  play_env_cfg=rsdr_cartpole_parity_env_cfg(play=True),
  rl_cfg=rsdr_cartpole_parity_runner_cfg(),
  runner_cls=RsdrRunner,
)
register_mjlab_task(
  task_id="Rsdr-Cartpole-Swingup",
  env_cfg=rsdr_cartpole_swingup_env_cfg(),
  play_env_cfg=rsdr_cartpole_swingup_env_cfg(play=True),
  rl_cfg=rsdr_cartpole_swingup_runner_cfg(),
  runner_cls=RsdrRunner,
)
for _name, _dist in (("HetStd", "hetstd"), ("Beta", "beta")):
  register_mjlab_task(
    task_id=f"Rsdr-Cartpole-Swingup-Parity-{_name}",
    env_cfg=rsdr_cartpole_parity_env_cfg(),
    play_env_cfg=rsdr_cartpole_parity_env_cfg(play=True),
    rl_cfg=rsdr_cartpole_parity_runner_cfg(_dist),
    runner_cls=RsdrRunner,
  )

from rsdr_mjwarp.tasks.fr3 import (  # noqa: E402
  fr3_pick_cube_env_cfg,
  fr3_pick_cube_ref_env_cfg,
  fr3_reach_env_cfg,
  fr3_runner_cfg,
)

# Reference task definition (playground PandaPickCube): gamma 0.97 as the reference PPO,
# score scale 1 (reference reward_scale_for_sampler), 2000 iterations x 4096 envs x 24
# steps = 197M steps (reference: 200M). PPO 8 epochs x 32 minibatches (256 gradient
# steps per iteration, closer to the reference's Brax update intensity): with mjlab's
# 5 x 4 the policy only reached the cube (NoDR pilot, 1000 iterations, success 0); with
# 8 x 32 it lifted it by iteration 250 (docs/reports/phase2_fr3.md).
register_mjlab_task(
  task_id="Rsdr-FR3-PickCube",
  env_cfg=fr3_pick_cube_ref_env_cfg(),
  play_env_cfg=fr3_pick_cube_ref_env_cfg(play=True),
  rl_cfg=fr3_runner_cfg(
    "rsdr_fr3_pick_cube_ref", "fr3_pick", success_command="lift_height", sampler_reward_scale=1.0, gamma=0.97,
    max_iterations=2000, ppo_epochs=8, ppo_minibatches=32,
  ),
  runner_cls=RsdrRunner,
)
register_mjlab_task(
  task_id="Rsdr-FR3-PickCube-Beta",
  env_cfg=fr3_pick_cube_ref_env_cfg(),
  play_env_cfg=fr3_pick_cube_ref_env_cfg(play=True),
  rl_cfg=fr3_runner_cfg(
    "rsdr_fr3_pick_cube_ref_beta", "fr3_pick", success_command="lift_height", sampler_reward_scale=1.0, gamma=0.97,
    max_iterations=2000, ppo_epochs=8, ppo_minibatches=32, distribution="beta",
  ),
  runner_cls=RsdrRunner,
)
# Exploration variants (pilots): reference integrated gripper; grasp-contact bonus.
for _suffix, _kw, _dist in (
  ("IntGrip", {"gripper": "integrated"}, None),
  ("GraspBonus", {"grasp_bonus": 0.25}, None),
  ("IntGrip-Tanh", {"gripper": "integrated", "squash": True}, "tanh"),
):
  register_mjlab_task(
    task_id=f"Rsdr-FR3-PickCube-{_suffix}",
    env_cfg=fr3_pick_cube_ref_env_cfg(**_kw),
    play_env_cfg=fr3_pick_cube_ref_env_cfg(play=True, **_kw),
    rl_cfg=fr3_runner_cfg(
      f"rsdr_fr3_pick_cube_ref_{_suffix.lower()}", "fr3_pick", success_command="lift_height", sampler_reward_scale=1.0,
      gamma=0.97, max_iterations=2000, ppo_epochs=8, ppo_minibatches=32, distribution=_dist,
    ),
    runner_cls=RsdrRunner,
  )
register_mjlab_task(
  task_id="Rsdr-FR3-PickCube-MjlabReward",
  env_cfg=fr3_pick_cube_env_cfg(),
  play_env_cfg=fr3_pick_cube_env_cfg(play=True),
  rl_cfg=fr3_runner_cfg("rsdr_fr3_pick_cube", "fr3_pick", success_command="lift_height"),
  runner_cls=RsdrRunner,
)
register_mjlab_task(
  task_id="Rsdr-FR3-Reach",
  env_cfg=fr3_reach_env_cfg(),
  play_env_cfg=fr3_reach_env_cfg(play=True),
  rl_cfg=fr3_runner_cfg("rsdr_fr3_reach", "fr3_reach"),
  runner_cls=RsdrRunner,
)

# Phase 3: safe reach (keep-out zone + joint limits; payload and soft-gain DR).
from rsdr_mjwarp.tasks.fr3_safe import fr3_safe_reach_env_cfg, fr3_safe_reach_runner_cfg  # noqa: E402

for _suffix, _alg in (("", "lagrangian"), ("-CaT", "cat"), ("-PPO", "ppo")):
  register_mjlab_task(
    task_id=f"Rsdr-FR3-SafeReach{_suffix}",
    env_cfg=fr3_safe_reach_env_cfg(),
    play_env_cfg=fr3_safe_reach_env_cfg(play=True),
    rl_cfg=fr3_safe_reach_runner_cfg(_alg),
    runner_cls=RsdrRunner,
  )

# Phase 3: safe pick (Phase 2 main pick task + drop / table-force costs).
from rsdr_mjwarp.tasks.fr3_safe import fr3_safe_pick_env_cfg, fr3_safe_pick_runner_cfg  # noqa: E402

for _suffix, _alg in (("", "lagrangian"), ("-CaT", "cat"), ("-PPO", "ppo")):
  register_mjlab_task(
    task_id=f"Rsdr-FR3-SafePickCube{_suffix}",
    env_cfg=fr3_safe_pick_env_cfg(),
    play_env_cfg=fr3_safe_pick_env_cfg(play=True),
    rl_cfg=fr3_safe_pick_runner_cfg(_alg),
    runner_cls=RsdrRunner,
  )
