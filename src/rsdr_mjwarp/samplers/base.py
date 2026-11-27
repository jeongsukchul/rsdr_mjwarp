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
