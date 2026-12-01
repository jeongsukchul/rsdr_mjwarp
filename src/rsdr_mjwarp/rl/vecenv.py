"""RSL-RL VecEnv wrapper that runs RSDR around mjlab's RslRlVecEnvWrapper.

RSL-RL sees the same interface as before. The wrapper
  * converts mjlab rewards back to raw per-step rewards for the sampler score
    (see rsdr_mjwarp.rl.reward) and passes ``r_env * ppo_reward_scale`` to PPO;
  * keeps xi per env according to the schedule:
      per_iteration  all envs get a new xi after every PPO update, applied at once,
                     mid-episode (JAX reference); score = window mean over the rollout;
      per_episode    each env has a queued xi that the reset term applies at its next
                     reset; score = episode mean. The sampler is updated with episodes
                     whose xi were drawn from its current state, or from up to
                     ``per_episode_max_lag`` earlier states (their GMM state is kept for
                     the importance weights). After each update the not yet applied
                     queued xi are redrawn from the new state.
``end_iteration`` is called by RsdrRunner right after the PPO update.

Safe tasks (``extras["cost"]`` present): the mean per-step cost of each env since its
last reset is tracked too, and ``rsdr_cfg.sampler_score`` picks the sampler score
(reward / lagrangian / cost, see RsdrCfg). ``lagrange_fn`` (set by RsdrRunner when the
algorithm has multipliers) returns the current lambda [K].

``log_importance_weight()`` gives, per env, log U(xi) - log q(xi) for the active xi, with q
the sampler state that drew it (stored at draw time; 0 for samplers without a density).
PPOLagrangian uses it for constraints under the uniform distribution
(``cost_importance_weighting``).
"""

from __future__ import annotations

from typing import Any

import torch

from rsdr_mjwarp.attach.terms import RsdrEnvState
from rsdr_mjwarp.rl.config import RsdrCfg
from rsdr_mjwarp.rl.reward import WindowScore, raw_reward_factor


def _stats(prefix: str, x: torch.Tensor) -> dict[str, float]:
  x = x.float()
  return {f"{prefix}_mean": float(x.mean()), f"{prefix}_min": float(x.min()), f"{prefix}_max": float(x.max())}


class RsdrVecEnv:
  def __init__(self, env, cfg: RsdrCfg, sampler, adapter):
    self.env = env
    self.rsdr_cfg = cfg
    self.sampler = sampler
    self.num_envs = env.num_envs
    self.num_actions = env.num_actions
    self.max_episode_length = env.max_episode_length
    self.device = env.device
    u = env.unwrapped
    self.state = RsdrEnvState(u, adapter, cfg.set_const_mode)
    u.rsdr = self.state
    self.factor = raw_reward_factor(u)
    self.score = WindowScore(self.num_envs, self.device, cfg.sampler_reward_scale)
    self._cost_total: torch.Tensor | None = None  # [num_envs, K] cost sum since reset
    self.lagrange_fn = None
    self._all = torch.arange(self.num_envs, device=self.device)
    self.iteration = 0
    self.generation = 0
    self._aux = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
    self._gen = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._pending_aux = self._aux.clone()
    self._pending_gen = self._gen.clone()
    low, high, _ = adapter.domain.tensors(self.device)
    self._log_uniform = -float(torch.log(high - low).sum())
    self._logq = torch.full((self.num_envs,), self._log_uniform, device=self.device)
    self._pending_logq = self._logq.clone()
    self._finished: list[tuple[torch.Tensor, ...]] = []
    self._snapshots: dict[int, Any] = {}
    self._snapshot()
    self._num_finished = 0
    # Non-finite rewards/observations seen since the last iteration, accumulated on the
    # device without a host sync (replaces RSL-RL's per-step check_nan when it is off).
    self._nonfinite = torch.zeros((), dtype=torch.bool, device=self.device)
    # Training-episode success rate (for a delayed sampler start), from mjlab's command
    # metric logged at each reset; None until num_envs episodes have finished.
    self._success_key = (
      f"Metrics/{cfg.eval_success_command}/episode_success" if cfg.sampler_start_success is not None else None
    )
    self._success_sum, self._success_n = 0.0, 0
    self.train_success: float | None = None

    xi, aux = self._draw(self.num_envs)
    self.state.apply_now(u, xi, self._all)
    self._aux[:] = aux
    self._logq[:] = self._log_density(xi)
    # Initial observation consistent with the initial xi (nothing is pending yet, so
    # the reset term leaves xi alone).
    self.env.reset()
    if cfg.schedule == "per_episode":
      self._queue(self._all)

  # VecEnv interface used by RSL-RL / mjlab's runner.

  @property
  def cfg(self):
    return self.env.cfg

  @property
  def unwrapped(self):
    return self.env.unwrapped

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return self.env.episode_length_buf

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:
    self.env.episode_length_buf = value

  def get_observations(self):
    return self.env.get_observations()

  def reset(self):
    return self.env.reset()

  def close(self) -> None:
    self.env.close()

  def __getattr__(self, name: str) -> Any:
    return getattr(self.env, name)

  def step(self, actions: torch.Tensor):
    per_episode = self.rsdr_cfg.schedule == "per_episode"
    xi_before = self.state.active_xi.clone() if per_episode else None
    obs, rew, dones, extras = self.env.step(actions)
    self._nonfinite |= ~torch.isfinite(rew).all()
    for value in obs.values():
      self._nonfinite |= ~torch.isfinite(value).all()
    self.score.add(rew / self.factor)
    if "cost" in extras:
      if self._cost_total is None:
        self._cost_total = torch.zeros_like(extras["cost"])
      self._cost_total += extras["cost"]
    if self._success_key is not None:
      value = extras.get("log", {}).get(self._success_key)
      if value is not None:
        n = int(dones.sum())
        self._success_sum += float(value) * n
        self._success_n += n
    if per_episode:
      done_ids = dones.nonzero(as_tuple=False).flatten()
      if len(done_ids) > 0:
        self._finish(done_ids, xi_before)
    return obs, rew * self.rsdr_cfg.ppo_reward_scale, dones, extras

  # RSDR.

  def sampler_scores(self) -> torch.Tensor:
    """Per-env sampler score J since the last reset (rsdr_cfg.sampler_score)."""
    j_r = self.score.value()
    kind = self.rsdr_cfg.sampler_score
    if kind == "reward":
      return j_r
    if self._cost_total is None:
      raise ValueError(f"sampler_score={kind!r} needs extras['cost'] from the env")
    mean_cost = self._cost_total / self.score.count.clamp(min=1)[:, None]  # [N, K]
    if kind == "cost_raw":
      return self._cost_total.sum(-1)  # episode cost, PPO-Lag units
    if kind == "cost_rate":
      return mean_cost.sum(-1)  # raw episode cost / trajectory length (steps since reset)
    if kind == "cost":
      return 1.0 - torch.clamp(self.rsdr_cfg.sampler_cost_scale * mean_cost.sum(-1), 0.0, 1.0)
    if kind == "lagrangian":
      lam = torch.zeros(mean_cost.shape[1], device=self.device) if self.lagrange_fn is None else self.lagrange_fn()
      dt = float(self.unwrapped.step_dt) if self.unwrapped.cfg.scale_rewards_by_dt else 1.0
      to_j = self.rsdr_cfg.sampler_reward_scale / (dt * self.rsdr_cfg.ppo_reward_scale)
      return j_r - to_j * (mean_cost * lam.to(self.device)).sum(-1)
    raise ValueError(f"unknown sampler_score {kind!r}")

  def _reset_cost(self, env_ids: torch.Tensor | None = None) -> None:
    if self._cost_total is not None:
      if env_ids is None:
        self._cost_total.zero_()
      else:
        self._cost_total[env_ids] = 0.0

  def _log_density(self, xi: torch.Tensor) -> torch.Tensor:
    """log q(xi) under the sampler's current state (uniform density if it has none)."""
    if not hasattr(self.sampler, "log_density"):
      return torch.full((xi.shape[0],), self._log_uniform, device=self.device)
    with torch.no_grad():
      return self.sampler.log_density(xi).to(self.device, torch.float32)

  def log_importance_weight(self) -> torch.Tensor:
    """log U(xi) - log q(xi) of each env's active xi, q = the state that drew it [num_envs]."""
    return self._log_uniform - self._logq

  def _draw(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    xi, aux = self.sampler.sample(n)
    aux = torch.full((n,), -1, dtype=torch.long) if aux is None else aux
    return xi.to(self.device, torch.float32), aux.to(self.device, torch.long)

  def _queue(self, env_ids: torch.Tensor) -> None:
    xi, aux = self._draw(len(env_ids))
    self.state.set_pending(xi, env_ids)
    self._pending_aux[env_ids] = aux
    self._pending_logq[env_ids] = self._log_density(xi)
    self._pending_gen[env_ids] = self.generation

  def _snapshot(self) -> None:
    """Keep the sampler state of each generation still usable for updates."""
    if hasattr(self.sampler, "snapshot"):
      self._snapshots[self.generation] = self.sampler.snapshot()
    lag = self.rsdr_cfg.per_episode_max_lag
    for g in [g for g in self._snapshots if g < self.generation - lag]:
      del self._snapshots[g]

  def _finish(self, done_ids: torch.Tensor, xi_before: torch.Tensor) -> None:
    usable = self._gen[done_ids] >= self.generation - self.rsdr_cfg.per_episode_max_lag
    current = done_ids[usable]
    if len(current) > 0:
      self._finished.append(
        (xi_before[current], self.sampler_scores()[current], self._aux[current], self._gen[current].clone())
      )
      self._num_finished += len(current)
    self.score.reset(done_ids)
    self._reset_cost(done_ids)
    # The reset term has applied the pending xi of these envs; queue the next one.
    self._aux[done_ids] = self._pending_aux[done_ids]
    self._gen[done_ids] = self._pending_gen[done_ids]
    self._logq[done_ids] = self._pending_logq[done_ids]
    self._queue(done_ids)

  def activate_sampler(self) -> None:
    """Start a DelayedSampler's inner sampler (between end_iteration and the next rollout).

    per_iteration: nothing has been collected with the current xi yet, so redraw it now.
    per_episode: episodes running or queued were drawn uniformly; moving the generation
    past per_episode_max_lag keeps them out of the inner sampler's updates.
    """
    self.sampler.activate()
    if self.rsdr_cfg.schedule == "per_iteration":
      xi, aux = self._draw(self.num_envs)
      self.state.apply_now(self.unwrapped, xi, self._all)
      self._aux[:] = aux
      self._logq[:] = self._log_density(xi)
      return
    self.generation += self.rsdr_cfg.per_episode_max_lag + 1
    self._snapshot()
    self._finished, self._num_finished = [], 0
    self._queue(self._all)

  def end_iteration(self) -> dict[str, float]:
    """Sampler update after the PPO update; returns scalars for the RSL-RL log."""
    if bool(self._nonfinite):
      raise ValueError(f"non-finite reward or observation during RSDR iteration {self.iteration}")
    self.iteration += 1
    if self.rsdr_cfg.schedule == "per_iteration":
      xi, scores, aux = self.state.active_xi.clone(), self.sampler_scores(), self._aux.clone()
      info = self.sampler.update(xi, scores, aux)
      info.update(_stats("rsdr/score", scores))
      new_xi, new_aux = self._draw(self.num_envs)
      self.state.apply_now(self.unwrapped, new_xi, self._all)
      self._aux[:] = new_aux
      self._logq[:] = self._log_density(new_xi)
      self.score.reset()
      self._reset_cost()
    else:
      info = {"rsdr/finished_current": float(self._num_finished)}
      if self._num_finished >= self.rsdr_cfg.per_episode_batch:
        k = self.rsdr_cfg.per_episode_batch
        xi, scores, aux, gen = (torch.cat(t)[:k] for t in zip(*self._finished))
        kwargs = {}
        if self.rsdr_cfg.per_episode_max_lag > 0 and self._snapshots:
          gens = sorted(int(g) for g in gen.unique())
          lookup = torch.full((max(gens) + 1,), -1, dtype=torch.long, device=gen.device)
          lookup[gens] = torch.arange(len(gens), device=gen.device)
          kwargs = {"gen_index": lookup[gen], "snapshots": [self._snapshots[g] for g in gens]}
          info["rsdr/lagged_fraction"] = float((gen < self.generation).float().mean())
        info.update(self.sampler.update(xi, scores, aux, **kwargs))
        info.update(_stats("rsdr/score", scores))
        self.generation += 1
        self._snapshot()
        self._finished, self._num_finished = [], 0
        # Queued xi are not applied yet: draw them from the updated sampler.
        self._queue(self._all)
    if self._success_key is not None and self._success_n >= self.num_envs:
      self.train_success = self._success_sum / self._success_n
      self._success_sum, self._success_n = 0.0, 0
    if self.train_success is not None:
      info["rsdr/train_success"] = self.train_success
    xi_now = self.state.active_xi
    for d, name in enumerate(self.state.adapter.domain.names):
      info.update(_stats(f"rsdr/xi_{name}", xi_now[:, d]))
    info["rsdr/set_const_calls"] = float(self.state.num_set_const)
    return info

  def state_dict(self) -> dict:
    return {
      "sampler": self.sampler.state_dict(),
      "iteration": self.iteration,
      "generation": self.generation,
    }

  def load_state_dict(self, sd: dict) -> None:
    self.sampler.load_state_dict(sd["sampler"])
    self.iteration = sd["iteration"]
    self.generation = sd["generation"]
    self._snapshots = {}
    self._snapshot()
