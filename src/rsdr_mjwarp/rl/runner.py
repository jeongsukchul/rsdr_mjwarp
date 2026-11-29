"""RsdrRunner: mjlab's OnPolicyRunner plus the RSDR sampler and grid evaluation.

The RSL-RL training loop is not copied or patched. The runner wraps the env in
RsdrVecEnv and shadows ``self.alg.update`` on this instance only, so every iteration is
  rollout (xi fixed) -> PPO update -> sampler update + new xi -> [grid evaluation] -> log.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields

import numpy as np
import torch
from mjlab.rl import MjlabOnPolicyRunner

from rsdr_mjwarp.attach.adapters import ADAPTERS
from rsdr_mjwarp.rl.config import RsdrCfg
from rsdr_mjwarp.rl.vecenv import RsdrVecEnv
from rsdr_mjwarp.samplers.base import DelayedSampler, DualBetaGMMVI, NominalSampler, RiskSensitiveGMMVI, UniformSampler
from rsdr_mjwarp.samplers.gmmvi.sampler import GMMVIConfig


def make_sampler(cfg: RsdrCfg, domain, episode_length: int | None = None):
  sampler = _make_sampler(cfg, domain, episode_length)
  if cfg.sampler_start_iteration > 0 or cfg.sampler_start_success is not None:
    if cfg.sampler in ("uniform", "nominal"):
      raise ValueError("a delayed sampler start needs an adaptive sampler")
    low, high, _ = domain.tensors("cpu")
    log_volume = float(torch.log(high - low).sum())
    sampler = DelayedSampler(sampler, UniformSampler(domain, seed=cfg.sampler_seed + 7919), log_volume)
  return sampler


def _make_sampler(cfg: RsdrCfg, domain, episode_length: int | None = None):
  if (cfg.sampler == "gmmvi_cost") != (cfg.sampler_score in ("cost_raw", "cost_rate")):
    raise ValueError("sampler='gmmvi_cost' goes with sampler_score='cost_raw' or 'cost_rate'")
  if cfg.sampler in ("gmmvi", "gmmvi_cost", "gmmvi_kl"):
    gcfg = GMMVIConfig(
      num_components=cfg.gmmvi_num_components,
      prior_scale=cfg.gmmvi_prior_scale,
      device=cfg.gmmvi_device,
      dtype=cfg.gmmvi_dtype,
    )
    if cfg.sampler == "gmmvi_cost":
      budget = sum(cfg.eval_cost_limits) if cfg.cost_beta_budget is None else cfg.cost_beta_budget
      if cfg.sampler_score == "cost_rate" and cfg.cost_beta_budget is None:
        if not episode_length:
          raise ValueError("sampler_score='cost_rate' needs the max episode length for the budget")
        budget = budget / episode_length  # per-episode budget -> per-step rate
      return DualBetaGMMVI(
        domain, gcfg, seed=cfg.sampler_seed, mode="cost", initial_beta=cfg.cost_beta_init, budget=budget,
        score_scale=cfg.cost_score_scale, dual_lr=cfg.cost_dual_lr, dual_update=cfg.cost_dual_update,
        ema_decay=cfg.cost_dual_ema_decay, violation_clip=cfg.cost_violation_clip,
        lambda_min=cfg.dual_lambda_min, lambda_max=cfg.dual_lambda_max, normalize=cfg.cost_normalize,
      )
    if cfg.sampler == "gmmvi_kl":
      return DualBetaGMMVI(
        domain, gcfg, seed=cfg.sampler_seed, mode="reward", initial_beta=cfg.beta, budget=cfg.reward_kl_radius,
        dual_lr=cfg.reward_dual_lr, dual_update="linear", ema_decay=cfg.reward_dual_ema_decay,
        violation_clip=cfg.reward_violation_clip, lambda_min=cfg.dual_lambda_min, lambda_max=cfg.dual_lambda_max,
      )
    return RiskSensitiveGMMVI(domain, cfg.beta, gcfg, seed=cfg.sampler_seed)
  if cfg.sampler == "uniform":
    return UniformSampler(domain, seed=cfg.sampler_seed)
  if cfg.sampler == "nominal":
    return NominalSampler(domain)
  raise ValueError(f"unknown sampler {cfg.sampler!r}")


def _rsdr_cfg(train_cfg: dict) -> RsdrCfg:
  raw = train_cfg.pop("rsdr", None) or {}
  known = {f.name for f in fields(RsdrCfg)}
  return RsdrCfg(**{k: v for k, v in raw.items() if k in known})


class RsdrRunner(MjlabOnPolicyRunner):
  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kwargs):
    self.rsdr_cfg = _rsdr_cfg(train_cfg)
    c = self.rsdr_cfg
    if c.sampler_start_success is not None and (c.eval_interval <= 0 or not c.eval_success_command):
      raise ValueError("sampler_start_success needs eval_interval > 0 and eval_success_command")
    adapter = ADAPTERS[self.rsdr_cfg.adapter]()
    sampler = make_sampler(self.rsdr_cfg, adapter.domain, getattr(env.unwrapped, "max_episode_length", None))
    rsdr_env = RsdrVecEnv(env, self.rsdr_cfg, sampler, adapter)
    super().__init__(rsdr_env, train_cfg, log_dir, device, **kwargs)
    self.rsdr_env = rsdr_env
    self._eval_adapter_cls = ADAPTERS[self.rsdr_cfg.adapter]
    self._evaluator = None
    self.eval_history: list[dict] = []
    ppo_update = self.alg.update

    def update_with_sampler() -> dict[str, float]:
      losses = ppo_update()
      stats = self.rsdr_env.end_iteration()
      it = self.rsdr_env.iteration
      if self.rsdr_cfg.eval_interval > 0 and it % self.rsdr_cfg.eval_interval == 0:
        stats.update({f"eval/{k}": v for k, v in self.evaluate(tag=str(it)).items()})
      if isinstance(self.rsdr_env.sampler, DelayedSampler):
        self._maybe_start_sampler(stats)
        stats["rsdr/sampler_active"] = float(self.rsdr_env.sampler.active)
      self._log_rsdr(stats)
      return losses

    self.alg.update = update_with_sampler
    if hasattr(self.alg, "lagrange"):  # PPO-Lagrangian: lambda for the "lagrangian" sampler score
      self.rsdr_env.lagrange_fn = lambda: self.alg.lagrange

  def _maybe_start_sampler(self, stats: dict[str, float]) -> None:
    """Delayed start: switch from uniform DR to the sampler once its conditions hold."""
    c, sampler = self.rsdr_cfg, self.rsdr_env.sampler
    if sampler.active or self.rsdr_env.iteration < c.sampler_start_iteration:
      return
    if c.sampler_start_success is not None:
      success = stats.get("eval/success_mean")
      if success is None or success < c.sampler_start_success:
        return
    self.rsdr_env.activate_sampler()
    print(f"[RSDR] sampler started at iteration {self.rsdr_env.iteration}")

  def _log_rsdr(self, stats: dict[str, float]) -> None:
    """Hand RSDR scalars to RSL-RL's logger as one episode-info entry of this iteration.

    Keys containing "/" are written under their own name (rsdr/*, gmm/*, eval/*) and
    printed with the episode extras, instead of being reported as losses.
    """
    if self.logger.writer is not None:
      self.logger.ep_extras.append({k: torch.tensor(float(v)) for k, v in stats.items()})

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    # mjlab's train script asks for random initial episode lengths; RSDR decides.
    if self.rsdr_cfg.eval_at_start and self.rsdr_env.iteration == 0 and self.rsdr_cfg.eval_interval > 0:
      self.evaluate(tag="0")
    super().learn(num_learning_iterations, init_at_random_ep_len=self.rsdr_cfg.init_at_random_ep_len)
    if self.rsdr_cfg.eval_interval > 0 and self.rsdr_env.iteration % self.rsdr_cfg.eval_interval != 0:
      self.evaluate(tag=str(self.rsdr_env.iteration))

  def evaluate(self, tag: str) -> dict[str, float]:
    if self._evaluator is None:
      from rsdr_mjwarp.evaluation.evaluator import GridEvaluator

      from rsdr_mjwarp.evaluation.metrics import evaluation_points

      c = self.rsdr_cfg
      adapter = self._eval_adapter_cls()
      points = evaluation_points(
        c.eval_points, c.eval_grid_size, c.eval_num_points, adapter.domain.low, adapter.domain.high, c.eval_seed
      )
      self._evaluator = GridEvaluator(
        self.env.unwrapped.cfg, adapter, c.set_const_mode, c.eval_grid_size,
        c.eval_num_seeds, c.eval_seed, str(self.env.device), seed_batch=c.eval_seed_batch, points=points,
        success_command=c.eval_success_command, cost_limits=tuple(c.eval_cost_limits),
      )
    policy = self.get_inference_policy(device=str(self.env.device))
    returns, stats = self._evaluator.evaluate(policy)
    self.alg.train_mode()
    stats = {"iteration": float(self.rsdr_env.iteration), **stats}
    self.eval_history.append(stats)
    if self.logger.log_dir is not None:
      out = os.path.join(self.logger.log_dir, "eval")
      os.makedirs(out, exist_ok=True)
      extra = {}
      sampler = self.rsdr_env.sampler
      if self._evaluator.last_success is not None:
        extra["success"] = self._evaluator.last_success
      if self._evaluator.last_costs is not None:
        extra["costs"] = self._evaluator.last_costs
        extra["cost_names"] = np.array(self._evaluator.cost_names)
      if hasattr(sampler, "log_density"):
        extra["sampler_log_density"] = sampler.log_density(torch.as_tensor(self._evaluator.grid)).cpu().numpy()
      np.savez_compressed(
        os.path.join(out, f"eval_{tag}.npz"), returns=returns, grid=self._evaluator.grid, **extra
      )
      with open(os.path.join(out, "summary.jsonl"), "a") as f:
        f.write(json.dumps({"tag": tag, **stats}) + "\n")
    print(f"[RSDR eval {tag}] " + " ".join(f"{k}={v:.2f}" for k, v in stats.items() if k in ("mean", "cvar10", "min", "success_mean", "success_cvar10", "eval_seconds") or k.startswith(("cost_", "violation_"))))
    return stats

  def save(self, path: str, infos=None) -> None:
    super().save(path, {**(infos or {}), "rsdr": self.rsdr_env.state_dict()})

  def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None) -> dict:
    infos = super().load(path, load_cfg, strict, map_location)
    if infos and "rsdr" in infos:
      self.rsdr_env.load_state_dict(infos["rsdr"])
    return infos
