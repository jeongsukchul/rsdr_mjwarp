"""Domain samplers with a common interface: sample a batch, update from per-sample scores.

``RiskSensitiveGMMVI`` targets nu_beta(xi) ∝ exp(beta * J(xi)) * Uniform(box);
``UniformSampler`` is uniform DR (the reference's ``ppo``); ``NominalSampler`` is no DR
(``ppo_nodr``). All return xi on the sampler's device; the caller moves it.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from rsdr_mjwarp.domain import BoxDomain
from rsdr_mjwarp.samplers.gmmvi.sampler import GMMVI, GMMVIConfig


class UniformSampler:
  def __init__(self, domain: BoxDomain, seed: int = 0, device: str = "cpu"):
    self.low, self.high, _ = domain.tensors(device)
    self.generator = torch.Generator(device=device).manual_seed(seed)

  def sample(self, n: int) -> tuple[torch.Tensor, Any]:
    u = torch.rand(n, self.low.shape[0], generator=self.generator, device=self.low.device)
    return self.low + (self.high - self.low) * u, None

  def update(self, xi: torch.Tensor, scores: torch.Tensor, aux: Any, **_) -> dict[str, float]:
    return {}

  def state_dict(self) -> dict:
    return {"generator": self.generator.get_state()}

  def load_state_dict(self, sd: dict) -> None:
    self.generator.set_state(sd["generator"])


class NominalSampler:
  def __init__(self, domain: BoxDomain, device: str = "cpu"):
    self.nominal = domain.tensors(device)[2]

  def sample(self, n: int) -> tuple[torch.Tensor, Any]:
    return self.nominal.expand(n, -1).clone(), None

  def update(self, xi: torch.Tensor, scores: torch.Tensor, aux: Any, **_) -> dict[str, float]:
    return {}

  def state_dict(self) -> dict:
    return {}

  def load_state_dict(self, sd: dict) -> None:
    pass


class RiskSensitiveGMMVI:
  """GMMVI with log target beta * J (train.py: target_lnpdf = beta * cumulated_values)."""

  def __init__(self, domain: BoxDomain, beta: float, cfg: GMMVIConfig | None = None, seed: int = 0):
    self.beta = beta
    cfg = cfg or GMMVIConfig()
    low, high, _ = domain.tensors(cfg.device, getattr(torch, cfg.dtype))
    self.gmmvi = GMMVI(low, high, cfg, seed=seed)

  def sample(self, n: int) -> tuple[torch.Tensor, Any]:
    return self.gmmvi.sample(n)

  def update(self, xi: torch.Tensor, scores: torch.Tensor, aux: Any, gen_index=None, snapshots=None) -> dict[str, float]:
    scores = scores.to(self.gmmvi.device, self.gmmvi.dtype)
    return self.gmmvi.update(xi, self.beta * scores, aux, gen_index=gen_index, snapshots=snapshots)

  def snapshot(self):
    return self.gmmvi.snapshot()

  def log_density(self, xi: torch.Tensor) -> torch.Tensor:
    return self.gmmvi.log_density(xi)

  def state_dict(self) -> dict:
    return {"beta": self.beta, "gmmvi": self.gmmvi.state_dict()}

  def load_state_dict(self, sd: dict) -> None:
    self.beta = sd["beta"]
    self.gmmvi.load_state_dict(sd["gmmvi"])


class DualBetaGMMVI(RiskSensitiveGMMVI):
  """GMMVI whose inverse temperature is set by a dual variable (port of gym-f1
  safe_racing.samplers.gmmvi.RewardCostGMMVISampler + samplers/dual.py, one sampler at a
  time: their base.yaml runs the cost sampler only, gmm_reward_fraction 0).

  mode="cost" (high-cost search, beta = 1 / lambda > 0): score C = episode cost (sum over
    steps and cost terms, the PPO-Lag units); log target = beta * score_scale * C.
    value = mean C of the batch (the completed episodes, i.e. their PPO-Lag feedback
    ``completed_cost_sums / count``); ema <- decay ema + (1 - decay) value (ema_0 = budget);
    violation = clip(ema - budget, +-violation_clip); lambda <- lambda - lr * violation
    ("linear") or log lambda <- log lambda - lr * violation ("log", multiplicative), clipped
    to [lambda_min, lambda_max]. Over budget beta grows, under budget it shrinks; with
    their defaults (log, lr 0.05, clip 0.05) by at most exp(0.0025) per update.
  mode="reward" (low-return search, beta = -1 / lambda < 0): log target = beta * J; value =
    KL(q || Uniform) estimated on the batch before the update (mean log q + log volume);
    ema as above (ema_0 = kl_radius); lambda <- clip(lambda + lr * clip(ema - kl_radius)):
    more KL than the radius -> larger lambda -> smaller |beta|.
  The beta used for an update is the one before the dual step (their order). Logged as in
  gym-f1: sampler/<mode>_target_beta_used, sampler/<mode>_beta (next), sampler/<mode>_dual_lambda,
  sampler/<mode>_ema, sampler/<mode>_budget_violation, and for cost
  sampler/cost_effective_raw_beta_used = beta * score_scale.

  normalize=True (cost mode, not in gym-f1): the score and the dual run on C~ = C / budget
  (1 = at budget), so the violation EMA(C~) - 1 is relative and violation_clip is a relative
  band (e.g. 0.5: proportional while the EMA is within +-50% of the budget). beta follows the
  RSDR sign convention: beta = -1/lambda < 0 on J = -C~, i.e. log target = beta * score_scale
  * J = |beta| * score_scale * C~ (the same high-cost search). Logged betas are then negative;
  sampler/cost_effective_raw_beta_used = beta * score_scale / budget (per raw cost unit).

  score_clip (cost mode, not in gym-f1): the score entering the log target is capped at
  score_clip * budget (score_clip = 1: every episode at or over the budget counts the same),
  so the target density ratio is bounded by exp(|beta| * score_scale * score_clip) and the
  GMM cannot collapse onto the single highest-cost xi. The dual still uses the unclipped
  mean cost (the constraint keeps its meaning). Logged: sampler/cost_score_clipped_fraction.
  """

  def __init__(
    self, domain: BoxDomain, cfg: GMMVIConfig | None = None, seed: int = 0, *, mode: str = "cost",
    initial_beta: float = 1.0, budget: float = 0.0, score_scale: float = 20.0, dual_lr: float = 0.05,
    dual_update: str = "log", ema_decay: float = 0.5, violation_clip: float | None = 0.05,
    lambda_min: float = 1e-3, lambda_max: float = 1e3, normalize: bool = False, score_clip: float | None = None,
  ):
    if mode not in ("cost", "reward"):
      raise ValueError(f"mode must be 'cost' or 'reward', got {mode!r}")
    if normalize and (mode != "cost" or budget <= 0):
      raise ValueError("normalize needs mode='cost' and a positive budget")
    if (mode == "cost" and not normalize) != (initial_beta > 0):
      raise ValueError(f"{mode} sampler needs beta {'> 0' if mode == 'cost' else '< 0'}, got {initial_beta}")
    if score_clip is not None and (mode != "cost" or budget <= 0 or score_clip <= 0):
      raise ValueError("score_clip needs mode='cost', a positive budget and a positive clip")
    if dual_update not in ("linear", "log"):
      raise ValueError("dual_update must be 'linear' or 'log'")
    if not 0.0 <= ema_decay < 1.0 or budget < 0 or not 0 < lambda_min < lambda_max:
      raise ValueError("bad dual settings")
    super().__init__(domain, initial_beta, cfg, seed)
    self.mode, self.budget, self.score_scale = mode, budget, score_scale
    self.dual_lr, self.dual_update, self.ema_decay, self.violation_clip = dual_lr, dual_update, ema_decay, violation_clip
    self.lambda_min, self.lambda_max = lambda_min, lambda_max
    self.normalize = normalize
    self.score_clip = score_clip
    # Normalized: score and dual in budget units (budget -> 1).
    self.norm = budget if normalize else 1.0
    self.dual = abs(1.0 / initial_beta)
    self.ema = budget / self.norm

  def _beta(self, dual: float) -> float:
    return 1.0 / dual if self.mode == "cost" and not self.normalize else -1.0 / dual

  def update(self, xi: torch.Tensor, scores: torch.Tensor, aux: Any, gen_index=None, snapshots=None) -> dict[str, float]:
    scores = scores.to(self.gmmvi.device, self.gmmvi.dtype) / self.norm
    beta_used = self._beta(self.dual)
    scale = self.score_scale if self.mode == "cost" else 1.0
    s = scores
    if self.score_clip is not None:  # cap at score_clip * budget (in the score's units)
      s = torch.clamp(scores, max=self.score_clip * self.budget / self.norm)
    # Normalized: beta < 0 on J = -C~ (same target as +|beta| on C~).
    target = beta_used * scale * (-s if self.normalize else s)
    info = self.gmmvi.update(xi, target, aux, gen_index=gen_index, snapshots=snapshots)
    value = float(scores.mean()) if self.mode == "cost" else info["gmm/kl_to_uniform"]
    self.ema = self.ema_decay * self.ema + (1.0 - self.ema_decay) * value
    violation = self.ema - self.budget / self.norm
    if self.violation_clip is not None:
      violation = min(max(violation, -self.violation_clip), self.violation_clip)
    # Cost: their learning rate is -cost_dual_lr (violation lowers lambda = raises beta).
    lr = -self.dual_lr if self.mode == "cost" else self.dual_lr
    if self.dual_update == "log":
      lo, hi = math.log(self.lambda_min), math.log(self.lambda_max)
      new = math.exp(min(max(math.log(min(max(self.dual, self.lambda_min), self.lambda_max)) + lr * violation, lo), hi))
    else:
      new = self.dual + lr * violation
    new = min(max(new, self.lambda_min), self.lambda_max)
    old, self.dual = self.dual, new
    self.beta = self._beta(new)
    m = self.mode
    info.update({
      f"sampler/{m}_target_beta_used": beta_used,
      f"sampler/{m}_beta": self.beta,
      f"sampler/{m}_dual_lambda": new,
      f"sampler/{m}_beta_relative_change": old / new - 1.0,
      f"sampler/{m}_ema": self.ema,
      f"sampler/{m}_value": value,
      f"sampler/{m}_budget": self.budget / self.norm,
      f"sampler/{m}_budget_violation": violation,
    })
    if m == "cost":
      info["sampler/cost_effective_raw_beta_used"] = beta_used * scale / self.norm
      if self.score_clip is not None:
        info["sampler/cost_score_clipped_fraction"] = float((scores > self.score_clip * self.budget / self.norm).float().mean())
    return info

  def state_dict(self) -> dict:
    return {**super().state_dict(), "dual": self.dual, "ema": self.ema}

  def load_state_dict(self, sd: dict) -> None:
    super().load_state_dict(sd)
    self.dual, self.ema = sd["dual"], sd["ema"]


class DelayedSampler:
  """Uniform DR until ``activate()``, then ``inner`` (e.g. the cost GMMVI once the policy
  grasps: before that the cost is exploration noise, not a property of xi).

  Before activation updates are no-ops, so the inner GMM and its dual stay at their
  initial values. The caller (RsdrVecEnv.activate_sampler) keeps episodes drawn
  uniformly out of the inner sampler's updates.
  """

  def __init__(self, inner, uniform: UniformSampler, box_log_volume: float):
    self.inner, self.uniform = inner, uniform
    self.active = False
    self._log_volume = box_log_volume

  def activate(self) -> None:
    self.active = True

  def sample(self, n: int) -> tuple[torch.Tensor, Any]:
    return self.inner.sample(n) if self.active else self.uniform.sample(n)

  def update(self, xi: torch.Tensor, scores: torch.Tensor, aux: Any, **kwargs) -> dict[str, float]:
    return self.inner.update(xi, scores, aux, **kwargs) if self.active else {}

  def snapshot(self):
    return self.inner.snapshot()

  def log_density(self, xi: torch.Tensor) -> torch.Tensor:
    if self.active:
      return self.inner.log_density(xi)
    return torch.full((xi.shape[0],), -self._log_volume, dtype=torch.float32, device=xi.device)

  def __getattr__(self, name: str):  # beta, dual, ... of the inner sampler
    if name in ("inner", "uniform", "active", "_log_volume"):
      raise AttributeError(name)
    return getattr(self.inner, name)

  def state_dict(self) -> dict:
    return {"active": self.active, "inner": self.inner.state_dict(), "uniform": self.uniform.state_dict()}

  def load_state_dict(self, sd: dict) -> None:
    self.active = sd["active"]
    self.inner.load_state_dict(sd["inner"])
    self.uniform.load_state_dict(sd["uniform"])
