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
