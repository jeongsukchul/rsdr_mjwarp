"""Domain samplers with a common interface: sample a batch, update from per-sample scores.

``RiskSensitiveGMMVI`` targets nu_beta(xi) ∝ exp(beta * J(xi)) * Uniform(box);
``UniformSampler`` is uniform DR (the reference's ``ppo``); ``NominalSampler`` is no DR
(``ppo_nodr``). All return xi on the sampler's device; the caller moves it.
"""

from __future__ import annotations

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


class CostScheduledGMMVI(RiskSensitiveGMMVI):
  """GMMVI on the rollout cost with a scheduled, non-decreasing beta (Safe-RSDR).

  The score of an episode is its raw cost C (sum over the cost terms of the per-step mean,
  i.e. a violation rate for indicator costs; ``sampler_score="cost_raw"``). The GMMVI log
  target is ``target_scale * beta_t * C`` with beta_t > 0, so high-cost xi get more mass.
  After each update, in raw cost units:

    ema    <- C_batch_mean (first update) or (1 - ema_rate) ema + ema_rate C_batch_mean
    rate    = clip(rate_gain * (ema - cost_budget), 0, max_rate)
    rate    = 0 if the realized KL(q || Uniform) of the sampler exceeds kl_budget (> 0)
    beta   <- beta * (1 + rate)

  With cost_budget 0 beta only grows or holds; at most max_rate per update (0.25%: 160
  updates at the cap take beta 1 -> 1.49). Logged per update: sampler/cost_target_beta_used
  (beta_t used now), sampler/cost_beta (beta_{t+1}), sampler/cost_effective_raw_beta_used
  (target_scale * beta_t), sampler/cost_ema, sampler/realized_kl, sampler/cost_beta_rate.
  """

  def __init__(
    self, domain: BoxDomain, beta: float, cfg: GMMVIConfig | None = None, seed: int = 0, *, target_scale: float = 20.0,
    cost_budget: float = 0.0, ema_rate: float = 0.1, rate_gain: float = 1.0, max_rate: float = 0.0025,
    kl_budget: float = 0.0,
  ):
    if beta <= 0:
      raise ValueError(f"cost-scheduled GMMVI needs beta > 0 (mass on high cost), got {beta}")
    super().__init__(domain, beta, cfg, seed)
    self.target_scale, self.cost_budget, self.ema_rate = target_scale, cost_budget, ema_rate
    self.rate_gain, self.max_rate, self.kl_budget = rate_gain, max_rate, kl_budget
    self.cost_ema: float | None = None

  def update(self, xi: torch.Tensor, scores: torch.Tensor, aux: Any, gen_index=None, snapshots=None) -> dict[str, float]:
    scores = scores.to(self.gmmvi.device, self.gmmvi.dtype)
    beta_used = self.beta
    effective = self.target_scale * beta_used
    info = self.gmmvi.update(xi, effective * scores, aux, gen_index=gen_index, snapshots=snapshots)
    c = float(scores.mean())
    self.cost_ema = c if self.cost_ema is None else (1.0 - self.ema_rate) * self.cost_ema + self.ema_rate * c
    rate = min(max(self.rate_gain * (self.cost_ema - self.cost_budget), 0.0), self.max_rate)
    realized_kl = info["gmm/kl_to_uniform"]
    if self.kl_budget > 0 and realized_kl > self.kl_budget:
      rate = 0.0
    self.beta = beta_used * (1.0 + rate)
    info.update({
      "sampler/cost_target_beta_used": beta_used,
      "sampler/cost_beta": self.beta,
      "sampler/cost_effective_raw_beta_used": effective,
      "sampler/cost_ema": self.cost_ema,
      "sampler/cost_batch_mean": c,
      "sampler/realized_kl": realized_kl,
      "sampler/cost_beta_rate": rate,
    })
    return info

  def state_dict(self) -> dict:
    return {**super().state_dict(), "cost_ema": self.cost_ema}

  def load_state_dict(self, sd: dict) -> None:
    super().load_state_dict(sd)
    self.cost_ema = sd.get("cost_ema")
